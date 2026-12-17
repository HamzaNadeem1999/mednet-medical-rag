"""Unit tests for rag.py.

They use fake embeddings and a fake chat model from langchain_core, so they run
offline in a couple of seconds with no AWS or Azure account.
"""

import json
import shutil
from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

import rag

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def embeddings():
    # Same text -> same vector, so searching for a chunk's exact text finds that chunk.
    return DeterministicFakeEmbedding(size=64)


@pytest.fixture
def chunks():
    return rag.split_documents(rag.load_pdfs(FIXTURES))


# --- Loading PDFs -----------------------------------------------------------


def test_load_pdfs_returns_one_document_per_page_with_source_and_page():
    pages = rag.load_pdfs(FIXTURES)

    found = [(p.metadata["source"], p.metadata["page"]) for p in pages]
    # diabetes.pdf page 2 is blank, so it is skipped, and page 3 keeps its real number.
    assert found == [("asthma.pdf", 1), ("asthma.pdf", 2), ("diabetes.pdf", 1), ("diabetes.pdf", 3)]
    assert "wheezing" in pages[0].page_content


def test_load_pdfs_finds_uppercase_extension(tmp_path):
    shutil.copy(FIXTURES / "asthma.pdf", tmp_path / "ASTHMA.PDF")
    assert len(rag.load_pdfs(tmp_path)) == 2


def test_load_pdfs_missing_folder_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        rag.load_pdfs(tmp_path / "does-not-exist")


def test_load_pdfs_folder_without_pdfs_raises(tmp_path):
    (tmp_path / "notes.txt").write_text("not a pdf")
    with pytest.raises(ValueError, match="No PDF files"):
        rag.load_pdfs(tmp_path)


# --- Splitting --------------------------------------------------------------


def test_split_documents_respects_size_and_keeps_metadata():
    page = Document(page_content="Asthma affects the airways. " * 100, metadata={"source": "a.pdf", "page": 7})

    pieces = rag.split_documents([page], chunk_size=200, chunk_overlap=50)

    assert len(pieces) > 1
    assert all(len(p.page_content) <= 200 for p in pieces)
    assert all(p.metadata == {"source": "a.pdf", "page": 7} for p in pieces)


# --- Index ------------------------------------------------------------------


def test_index_save_and_load_round_trip(tmp_path, chunks, embeddings):
    rag.FaissIndex.build(chunks, embeddings).save(tmp_path)

    # Only plain files: the FAISS index and JSON. No pickle.
    assert sorted(p.name for p in tmp_path.iterdir()) == ["chunks.json", "index.faiss"]
    assert len(json.loads((tmp_path / "chunks.json").read_text())) == len(chunks)

    loaded = rag.FaissIndex.load(tmp_path)
    target = chunks[2]
    results = loaded.search(target.page_content, embeddings, k=3)

    assert results[0][0].page_content == target.page_content
    assert results[0][0].metadata == target.metadata
    assert results[0][1] == pytest.approx(1.0, abs=1e-5)  # identical text, cosine similarity 1
    scores = [score for _, score in results]
    assert scores == sorted(scores, reverse=True)


def test_search_with_k_larger_than_index_returns_every_chunk(chunks, embeddings):
    index = rag.FaissIndex.build(chunks[:2], embeddings)
    assert len(index.search("asthma", embeddings, k=10)) == 2


def test_search_with_a_different_embedding_model_raises(chunks, embeddings):
    index = rag.FaissIndex.build(chunks, embeddings)
    with pytest.raises(ValueError, match="different embedding model"):
        index.search("asthma", DeterministicFakeEmbedding(size=32))


def test_load_missing_index_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        rag.FaissIndex.load(tmp_path)


def test_build_index_end_to_end(tmp_path, embeddings):
    count = rag.build_index(FIXTURES, tmp_path / "index", embeddings)

    assert count >= 4  # at least one chunk per non-blank page
    assert rag.FaissIndex.load(tmp_path / "index").index.ntotal == count


# --- Prompt and answering ----------------------------------------------------


def test_format_context_numbers_and_labels_each_chunk():
    context = rag.format_context(
        [
            Document(page_content="First text", metadata={"source": "a.pdf", "page": 1}),
            Document(page_content="Second text", metadata={"source": "b.pdf", "page": 9}),
        ]
    )
    assert context == "[1] (source: a.pdf, page 1)\nFirst text\n\n[2] (source: b.pdf, page 9)\nSecond text"


def test_generate_answer_sends_rules_context_and_question_to_the_model():
    received = []

    def fake_model(messages):
        received.append(messages)
        return AIMessage(content="Wheezing and coughing are common [1].")

    chunk = Document(page_content="Symptoms include wheezing.", metadata={"source": "asthma.pdf", "page": 1})
    answer = rag.generate_answer("  What are asthma symptoms?  ", [chunk], RunnableLambda(fake_model))

    assert answer.text == "Wheezing and coughing are common [1]."
    assert answer.sources == [chunk]

    system, human = received[0]
    assert system.type == "system" and "ONLY" in system.content
    assert "[1] (source: asthma.pdf, page 1)" in human.content
    assert "Question: What are asthma symptoms?" in human.content  # whitespace trimmed


def test_generate_answer_without_chunks_does_not_call_the_model():
    def must_not_be_called(_messages):
        raise AssertionError("model was called")

    answer = rag.generate_answer("Anything?", [], RunnableLambda(must_not_be_called))
    assert "couldn't find" in answer.text
    assert answer.sources == []


@pytest.mark.parametrize("question", ["", "   ", None])
def test_empty_question_is_rejected(question, chunks, embeddings):
    index = rag.FaissIndex.build(chunks, embeddings)
    with pytest.raises(ValueError, match="enter a question"):
        rag.answer_question(question, index, embeddings, RunnableLambda(lambda m: AIMessage(content="")))


def test_answer_question_uses_retrieved_chunks(chunks, embeddings):
    index = rag.FaissIndex.build(chunks, embeddings)
    model = RunnableLambda(lambda messages: AIMessage(content="ok"))

    answer = rag.answer_question(chunks[0].page_content, index, embeddings, model, k=2)

    assert len(answer.sources) == 2
    assert answer.sources[0].page_content == chunks[0].page_content


# --- Model configuration -----------------------------------------------------

AZURE_VARS = ("AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_DEPLOYMENT")


def test_azure_is_offered_only_when_fully_configured(monkeypatch):
    for name in AZURE_VARS:
        monkeypatch.delenv(name, raising=False)
    assert rag.available_models() == ["Claude", "Amazon Nova"]

    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com/")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key")
    assert rag.available_models() == ["Claude", "Amazon Nova"]  # deployment still missing

    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "my-deployment")
    assert rag.available_models() == ["Claude", "Amazon Nova", "Azure OpenAI"]


def test_model_ids_come_from_env_with_defaults(monkeypatch):
    monkeypatch.delenv("BEDROCK_CLAUDE_MODEL", raising=False)
    monkeypatch.setenv("BEDROCK_NOVA_MODEL", "")  # empty value falls back to the default
    assert rag.model_id("Claude") == rag.DEFAULT_CLAUDE_MODEL
    assert rag.model_id("Amazon Nova") == rag.DEFAULT_NOVA_MODEL

    monkeypatch.setenv("BEDROCK_CLAUDE_MODEL", "global.anthropic.claude-sonnet-5-5")
    assert rag.model_id("Claude") == "global.anthropic.claude-sonnet-5-5"


def test_chat_models_are_created_with_the_right_settings(monkeypatch):
    # Creating the clients makes no network calls, so this runs without credentials.
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    monkeypatch.delenv("BEDROCK_CLAUDE_MODEL", raising=False)
    claude = rag.get_chat_model("Claude")
    assert claude.model_id == rag.DEFAULT_CLAUDE_MODEL
    assert claude.region_name == "us-west-2"
    assert claude.max_tokens == rag.MAX_ANSWER_TOKENS

    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com/")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "my-deployment")
    azure = rag.get_chat_model("Azure OpenAI")
    assert azure.model_name == "my-deployment"
    assert azure.openai_api_base == "https://example.openai.azure.com/openai/v1/"


def test_unknown_model_name_raises():
    with pytest.raises(ValueError, match="Unknown model"):
        rag.get_chat_model("Gemini")
