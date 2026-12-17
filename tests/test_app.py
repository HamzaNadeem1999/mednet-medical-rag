"""UI tests: run app.py headlessly with Streamlit's AppTest and click through it.

The Bedrock models are swapped for fakes, so no AWS account is needed.
"""

import os
from pathlib import Path

import pytest
import streamlit as st
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from streamlit.testing.v1 import AppTest

import rag

APP = str(Path(__file__).parent.parent / "app.py")
FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def isolated_app(monkeypatch):
    st.cache_resource.clear()
    for name in ("AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_DEPLOYMENT"):
        monkeypatch.delenv(name, raising=False)
    yield
    st.cache_resource.clear()


@pytest.fixture
def fake_models(tmp_path, monkeypatch):
    embeddings = DeterministicFakeEmbedding(size=64)
    monkeypatch.setattr(rag, "get_embeddings", lambda: embeddings)
    monkeypatch.setattr(
        rag, "get_chat_model", lambda name: FakeListChatModel(responses=[f"Answer from {name} [1]"])
    )
    monkeypatch.setenv("PDF_FOLDER", str(FIXTURES))
    monkeypatch.setenv("INDEX_FOLDER", str(tmp_path / "index"))


def build_test_index():
    rag.build_index(FIXTURES, os.environ["INDEX_FOLDER"], rag.get_embeddings())


def click(app, label):
    next(b for b in app.button if b.label == label).click().run()


def markdown_text(app):
    return [m.value for m in app.markdown]


def test_without_an_index_the_app_explains_what_to_do(tmp_path, monkeypatch):
    monkeypatch.setenv("INDEX_FOLDER", str(tmp_path / "missing"))
    app = AppTest.from_file(APP).run()

    assert not app.exception
    assert "No index yet" in app.info[0].value
    assert "not medical advice" in app.warning[0].value


def test_build_index_then_ask_one_model(fake_models):
    app = AppTest.from_file(APP).run()
    click(app, "Build / update index")
    assert "Indexed" in app.success[0].value

    app.text_input[0].input("What triggers asthma?").run()
    click(app, "Ask Claude")

    assert not app.exception
    assert "Answer from Claude [1]" in markdown_text(app)
    assert app.expander[0].label.startswith("Sources (")


def test_compare_all_shows_every_model(fake_models):
    build_test_index()
    app = AppTest.from_file(APP).run()
    app.text_input[0].input("What are the symptoms of type 2 diabetes?").run()
    click(app, "Compare all")

    assert not app.exception
    assert [s.value for s in app.subheader] == ["Claude", "Amazon Nova"]
    texts = markdown_text(app)
    assert "Answer from Claude [1]" in texts and "Answer from Amazon Nova [1]" in texts


def test_empty_question_shows_a_warning(fake_models):
    build_test_index()
    app = AppTest.from_file(APP).run()
    click(app, "Ask Amazon Nova")

    assert any("Type a question first" in w.value for w in app.warning)


def test_model_errors_are_shown_not_raised(fake_models, monkeypatch):
    build_test_index()

    def broken_model(name):
        raise RuntimeError("AccessDeniedException: model not enabled")

    monkeypatch.setattr(rag, "get_chat_model", broken_model)
    app = AppTest.from_file(APP).run()
    app.text_input[0].input("What triggers asthma?").run()
    click(app, "Ask Claude")

    assert not app.exception
    assert "AccessDeniedException" in app.error[0].value
