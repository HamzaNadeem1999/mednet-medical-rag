"""Core logic for MedChat: load PDFs, build a FAISS index, retrieve passages, answer.

There is no Streamlit code in this file, so all of it can be unit-tested
without a browser, AWS credentials or network access (see tests/).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
from langchain_aws import BedrockEmbeddings, ChatBedrockConverse
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# About 1,000 characters is a few paragraphs: small enough that each chunk is
# about one topic (so search is precise), large enough to keep its context.
CHUNK_SIZE = 1000
# Overlap means a sentence cut at a chunk boundary still appears whole in one chunk.
CHUNK_OVERLAP = 150
# How many chunks are sent to the model with each question.
TOP_K = 4
# Upper limit on answer length (the prompt asks for 150-250 words, roughly 350 tokens).
MAX_ANSWER_TOKENS = 1024

DEFAULT_REGION = "us-east-1"
DEFAULT_EMBEDDING_MODEL = "amazon.titan-embed-text-v2:0"
# Newer Bedrock models are called through a cross-region "inference profile",
# which is the model ID with a geography prefix such as "us." or "global.".
DEFAULT_CLAUDE_MODEL = "us.anthropic.claude-sonnet-4-6"
DEFAULT_NOVA_MODEL = "us.amazon.nova-2-lite-v1:0"

AZURE_OPENAI = "Azure OpenAI"
# Display name -> (environment variable that overrides the model ID, default model ID)
BEDROCK_MODELS = {
    "Claude": ("BEDROCK_CLAUDE_MODEL", DEFAULT_CLAUDE_MODEL),
    "Amazon Nova": ("BEDROCK_NOVA_MODEL", DEFAULT_NOVA_MODEL),
}

# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are MedChat, an assistant that answers health questions using ONLY the numbered reference excerpts you are given.

Rules:
- Base every statement on the excerpts. If they do not contain the answer, reply "I couldn't find this in the provided documents." Do not use outside knowledge.
- Cite the excerpts you used by number in square brackets, for example [1] or [2][3].
- Write a clear answer of about 150-250 words, using short paragraphs or bullet points.
- Give general information only, not a diagnosis, a treatment plan or personal medication doses. For personal concerns, suggest seeing a doctor.
- If the question describes possible emergency symptoms (such as chest pain, difficulty breathing or signs of a stroke), first tell the user to contact emergency services immediately."""

HUMAN_PROMPT = """<excerpts>
{context}
</excerpts>

Question: {question}"""

PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", HUMAN_PROMPT)])

# ---------------------------------------------------------------------------
# Loading and splitting PDFs
# ---------------------------------------------------------------------------


def load_pdfs(folder: str | Path) -> list[Document]:
    """Read every PDF in `folder` and return one Document per page that has text.

    Each Document keeps the file name and the real page number, so answers can
    point back to where the information came from.
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"PDF folder not found: {folder}")

    pdf_paths = sorted(p for p in folder.iterdir() if p.suffix.lower() == ".pdf")
    if not pdf_paths:
        raise ValueError(f"No PDF files found in {folder}")

    pages = []
    for path in pdf_paths:
        for page_number, page in enumerate(PdfReader(path).pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:  # skip blank or image-only pages
                pages.append(
                    Document(page_content=text, metadata={"source": path.name, "page": page_number})
                )

    if not pages:
        raise ValueError(
            f"The PDFs in {folder} contain no extractable text. Scanned PDFs need OCR first."
        )
    return pages


def split_documents(
    pages: list[Document], chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP
) -> list[Document]:
    """Split pages into overlapping chunks. Each chunk keeps its page's metadata."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(pages)


# ---------------------------------------------------------------------------
# Vector index
# ---------------------------------------------------------------------------


class FaissIndex:
    """A FAISS index plus the text chunks it was built from.

    Saved as two plain files: `index.faiss` (the vectors) and `chunks.json`
    (the text and metadata). Nothing is pickled, so loading an index can't
    run arbitrary code.
    """

    INDEX_FILE = "index.faiss"
    CHUNKS_FILE = "chunks.json"

    def __init__(self, index: faiss.Index, chunks: list[Document]):
        self.index = index
        self.chunks = chunks

    @classmethod
    def build(cls, chunks: list[Document], embeddings: Embeddings) -> FaissIndex:
        if not chunks:
            raise ValueError("There are no chunks to index.")
        vectors = _unit_vectors(embeddings.embed_documents([c.page_content for c in chunks]))
        # With unit-length vectors, inner product equals cosine similarity.
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        return cls(index, chunks)

    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(folder / self.INDEX_FILE))
        records = [{"text": c.page_content, "metadata": c.metadata} for c in self.chunks]
        (folder / self.CHUNKS_FILE).write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, folder: str | Path) -> FaissIndex:
        folder = Path(folder)
        index_path, chunks_path = folder / cls.INDEX_FILE, folder / cls.CHUNKS_FILE
        if not (index_path.exists() and chunks_path.exists()):
            raise FileNotFoundError(f"No index found in {folder}. Build the index first.")
        index = faiss.read_index(str(index_path))
        records = json.loads(chunks_path.read_text(encoding="utf-8"))
        chunks = [Document(page_content=r["text"], metadata=r["metadata"]) for r in records]
        return cls(index, chunks)

    def search(self, query: str, embeddings: Embeddings, k: int = TOP_K) -> list[tuple[Document, float]]:
        """Return up to k (chunk, similarity score) pairs, most similar first."""
        query_vector = _unit_vectors([embeddings.embed_query(query)])
        if query_vector.shape[1] != self.index.d:
            raise ValueError(
                "The index was built with a different embedding model. Rebuild the index."
            )
        k = min(k, self.index.ntotal)
        scores, ids = self.index.search(query_vector, k)
        return [(self.chunks[i], float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]


def _unit_vectors(vectors: list[list[float]]) -> np.ndarray:
    array = np.asarray(vectors, dtype="float32")
    faiss.normalize_L2(array)
    return array


def build_index(pdf_folder: str | Path, index_folder: str | Path, embeddings: Embeddings) -> int:
    """Load, split, embed and save. Returns the number of chunks indexed.

    The old index is only replaced after the new one has been built, so a
    failure halfway through leaves the previous index usable.
    """
    chunks = split_documents(load_pdfs(pdf_folder))
    FaissIndex.build(chunks, embeddings).save(index_folder)
    return len(chunks)


# ---------------------------------------------------------------------------
# Retrieval and answering
# ---------------------------------------------------------------------------


@dataclass
class Answer:
    text: str
    sources: list[Document]


def format_context(chunks: list[Document]) -> str:
    """Number each chunk and label it with its source, so the model can cite it."""
    blocks = []
    for number, chunk in enumerate(chunks, start=1):
        source = chunk.metadata.get("source", "unknown")
        page = chunk.metadata.get("page", "?")
        blocks.append(f"[{number}] (source: {source}, page {page})\n{chunk.page_content}")
    return "\n\n".join(blocks)


def retrieve(question: str, index: FaissIndex, embeddings: Embeddings, k: int = TOP_K) -> list[Document]:
    question = _clean_question(question)
    return [chunk for chunk, _score in index.search(question, embeddings, k)]


def generate_answer(question: str, chunks: list[Document], llm: Runnable) -> Answer:
    question = _clean_question(question)
    if not chunks:
        return Answer("I couldn't find anything relevant in the provided documents.", [])
    messages = PROMPT.format_messages(context=format_context(chunks), question=question)
    response = llm.invoke(messages)
    text = response.text if isinstance(response, BaseMessage) else str(response)
    return Answer(text=text, sources=chunks)


def answer_question(
    question: str, index: FaissIndex, embeddings: Embeddings, llm: Runnable, k: int = TOP_K
) -> Answer:
    """Retrieve the most relevant chunks, then ask the model to answer from them."""
    return generate_answer(question, retrieve(question, index, embeddings, k), llm)


def _clean_question(question: str) -> str:
    question = (question or "").strip()
    if not question:
        raise ValueError("Please enter a question.")
    return question


# ---------------------------------------------------------------------------
# Models (configured through environment variables; see .env.example)
# ---------------------------------------------------------------------------


def _region() -> str:
    return os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or DEFAULT_REGION


def _azure_configured() -> bool:
    names = ("AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_DEPLOYMENT")
    return all(os.getenv(name) for name in names)


def get_embeddings() -> Embeddings:
    model = os.getenv("BEDROCK_EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL
    return BedrockEmbeddings(model_id=model, region_name=_region())


def available_models() -> list[str]:
    """Claude and Amazon Nova always; Azure OpenAI only when its settings are present."""
    models = list(BEDROCK_MODELS)
    if _azure_configured():
        models.append(AZURE_OPENAI)
    return models


def model_id(name: str) -> str:
    if name in BEDROCK_MODELS:
        env_var, default = BEDROCK_MODELS[name]
        return os.getenv(env_var) or default
    if name == AZURE_OPENAI:
        return os.getenv("AZURE_OPENAI_DEPLOYMENT", "")
    raise ValueError(f"Unknown model: {name}")


def get_chat_model(name: str) -> BaseChatModel:
    if name in BEDROCK_MODELS:
        # The Converse API gives Claude, Amazon Nova and other Bedrock models one common
        # request format, so the same class works for all of them.
        return ChatBedrockConverse(
            model=model_id(name), region_name=_region(), max_tokens=MAX_ANSWER_TOKENS
        )
    if name == AZURE_OPENAI:
        if not _azure_configured():
            raise ValueError("Azure OpenAI is not configured. See .env.example.")
        # Azure's v1 API works with the standard OpenAI client and needs no api-version.
        # No token limit is set here: on reasoning models the limit also counts
        # hidden reasoning tokens, and a low limit can return an empty answer.
        endpoint = os.environ["AZURE_OPENAI_ENDPOINT"].rstrip("/")
        return ChatOpenAI(
            model=os.environ["AZURE_OPENAI_DEPLOYMENT"],
            base_url=f"{endpoint}/openai/v1/",
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
        )
    raise ValueError(f"Unknown model: {name}")
