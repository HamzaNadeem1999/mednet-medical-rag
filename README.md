# MedNet

*Originally a 2024 Colab prototype (Llama 2, Claude 3); rebuilt in 2026 as a tested, runnable app.*

A retrieval-augmented generation (RAG) chatbot that answers health questions from your own medical PDFs, with citations. You can ask Claude, Amazon Nova or Azure OpenAI, or compare their answers side by side on the same retrieved passages.

**Stack:** Python, Streamlit, LangChain, Amazon Bedrock (Claude Sonnet 4.6, Amazon Nova 2 Lite, Titan Text Embeddings V2), FAISS, optional Azure OpenAI, pytest.

> MedNet gives general information from the documents you load. It is not medical advice.

## How it works

1. **Ingest:** reads every PDF in `data/`, one document per page, keeping the file name and page number.
2. **Chunk:** splits pages into ~1,000-character chunks with 150 characters of overlap.
3. **Embed and index:** turns each chunk into a vector with Titan Text Embeddings V2 and stores the vectors in a FAISS index (`faiss_index/`).
4. **Retrieve:** embeds the question and finds the 4 most similar chunks (cosine similarity).
5. **Answer:** sends the numbered chunks and the question to the chosen model, which must answer only from them and cite them as [1], [2]...
6. **Show sources:** the page lists the file and page of every passage used.

## Project layout

```
app.py              Streamlit user interface
rag.py              Loading, chunking, FAISS index, prompt, model setup
check_setup.py      Checks your AWS/Azure setup with one tiny request per model
tests/              26 pytest tests (run offline with fake models)
  fixtures/         Two small sample PDFs used by the tests
data/               Put your PDFs here (ignored by git)
.env.example        Settings template
DESIGN_NOTES.md     What changed from the 2024 prototype, and why
```

## Setup

You need Python 3.10 or newer and an AWS account with Amazon Bedrock.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # then edit .env if you need to
aws configure                      # if your AWS credentials aren't set up yet
```

**First-run checklist for Bedrock**

- In the Bedrock console, open the model catalog and make sure Claude Sonnet 4.6, Amazon Nova 2 Lite and Titan Text Embeddings V2 are available to your account.
- Anthropic models need a one-time use-case form per account. If the console doesn't show it, submit it with the `put_use_case_for_model_access` call in boto3 (fields: companyName, companyWebsite, intendedUsers, industryOption, otherIndustryOption, useCases), then wait about 15 minutes.
- Keep `AWS_REGION=us-east-1` unless you have a reason to change it. The default model IDs use US inference profiles, which work from anywhere, including India. If you switch to a non-US region, use `global.anthropic.claude-sonnet-4-6` for Claude and check that your second model is offered in that region.
- Your AWS user or role needs permission for `bedrock:InvokeModel`.

**Optional: Azure OpenAI.** Set `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY` and `AZURE_OPENAI_DEPLOYMENT` in `.env` and an **Ask Azure OpenAI** button appears. It uses Azure's v1 API, so no API version is needed.

## Run

```bash
python check_setup.py              # optional: confirms credentials and model access
streamlit run app.py
```

1. Copy your PDFs into `data/`.
2. Click **Build / update index** in the sidebar (large books take a few minutes).
3. Type a question and click a model button, or **Compare all**.

## Test

```bash
pip install -r requirements-dev.txt
pytest
```

The tests use fake embeddings and fake chat models, so they need no AWS or Azure account and run in a few seconds. They cover PDF loading, chunking, saving and loading the index, search, the prompt, model configuration, and the Streamlit UI (via Streamlit's `AppTest`).

## Limitations

- Each question is answered on its own; there is no conversation memory.
- Scanned PDFs (images of text) need OCR before they can be indexed.
- Indexing calls the embedding model once per chunk, so a large book takes several minutes.
- Bedrock retires models over time. Model IDs live in `.env`, so switching is a one-line change.
- There is no evaluation set yet, so answer quality has not been measured (see `DESIGN_NOTES.md`).
