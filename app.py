"""MedChat: a Streamlit app for asking health questions about your own medical PDFs.

Run with:  streamlit run app.py
"""

import os

import streamlit as st
from dotenv import load_dotenv

import rag

load_dotenv()  # read settings from a .env file, if there is one

PDF_FOLDER = os.getenv("PDF_FOLDER") or "data"
INDEX_FOLDER = os.getenv("INDEX_FOLDER") or "faiss_index"

DISCLAIMER = (
    "MedChat gives general information from the documents you load. It is not medical "
    "advice and it can make mistakes. For personal health concerns, talk to a doctor. "
    "In an emergency, call your local emergency number."
)
SNIPPET_LENGTH = 500


# st.cache_resource keeps these objects between reruns, so the index is read
# from disk once instead of on every click.
@st.cache_resource
def get_embeddings():
    return rag.get_embeddings()


@st.cache_resource
def get_chat_model(name: str):
    return rag.get_chat_model(name)


@st.cache_resource
def load_index(folder: str):
    return rag.FaissIndex.load(folder)


def show_sidebar():
    with st.sidebar:
        st.header("Knowledge base")
        st.caption(f"PDFs are read from the `{PDF_FOLDER}` folder.")
        if st.button("Build / update index"):
            with st.spinner("Reading PDFs and creating embeddings. Large files can take a few minutes..."):
                try:
                    count = rag.build_index(PDF_FOLDER, INDEX_FOLDER, get_embeddings())
                except Exception as error:
                    st.error(f"Indexing failed: {error}")
                else:
                    load_index.clear()  # make the next search use the new index
                    st.success(f"Indexed {count} chunks.")

        st.header("Models")
        for name in rag.available_models():
            st.caption(f"{name}: `{rag.model_id(name)}`")


def show_answer(name: str, question: str, chunks):
    try:
        answer = rag.generate_answer(question, chunks, get_chat_model(name))
    except Exception as error:  # show the problem on the page instead of crashing the app
        st.error(f"{name} couldn't answer: {error}")
        st.caption("Check your credentials, region, and that the model is enabled in your account.")
        return
    st.markdown(answer.text)


def show_sources(chunks):
    with st.expander(f"Sources ({len(chunks)} passages)"):
        for number, chunk in enumerate(chunks, start=1):
            source = chunk.metadata.get("source", "unknown")
            page = chunk.metadata.get("page", "?")
            text = chunk.page_content
            snippet = text if len(text) <= SNIPPET_LENGTH else text[:SNIPPET_LENGTH] + "..."
            st.markdown(f"**[{number}] {source}, page {page}**")
            st.caption(snippet)


def main():
    st.set_page_config(page_title="MedChat", page_icon="🩺")
    st.title("MedChat")
    st.caption("Ask health questions and get answers drawn from your own medical PDFs, with sources.")
    st.warning(DISCLAIMER)
    show_sidebar()

    try:
        index = load_index(INDEX_FOLDER)
    except FileNotFoundError:
        st.info(
            f"No index yet. Put your PDFs in the `{PDF_FOLDER}` folder, then click "
            "**Build / update index** in the sidebar."
        )
        return

    question = st.text_input(
        "Your question", placeholder="e.g. What are the early symptoms of type 2 diabetes?"
    )

    models = rag.available_models()
    columns = st.columns(len(models) + 1)
    chosen = []
    for column, name in zip(columns, models):
        if column.button(f"Ask {name}"):
            chosen = [name]
    if columns[-1].button("Compare all", type="primary"):
        chosen = models

    if not chosen:
        return
    if not question.strip():
        st.warning("Type a question first.")
        return

    # Search once and give every model the same passages, so a comparison is fair.
    try:
        chunks = rag.retrieve(question, index, get_embeddings())
    except Exception as error:
        st.error(f"Search failed: {error}")
        return

    if len(chosen) == 1:
        show_answer(chosen[0], question, chunks)
    else:
        for column, name in zip(st.columns(len(chosen)), chosen):
            with column:
                st.subheader(name)
                show_answer(name, question, chunks)

    if chunks:
        show_sources(chunks)


if __name__ == "__main__":
    main()
