# Design notes: what changed from the 2024 prototype, and why

The original was a Colab export (`building_medical_chatbot_with_claude3.py`). Line numbers below refer to that file. Each item gives the problem and the fix.

## Part 1: Bugs that stopped it from running

### 1. Notebook commands in a Python file (lines 10, 12, 20)
**Problem:** `!pip install ...` only works inside Colab or Jupyter. In a `.py` file it's a syntax error, so the app could never start.
**Fix:** Dependencies moved to `requirements.txt`, with version ranges.

### 2. Syntax error and wrong variable names when building the index (lines 62-63)
**Problem:** `FAISS.from_documents(,bedrock_embeddings)` is missing the `docs` argument, which is a syntax error. The result was saved to `vectorstore_false`, but the next line used `vectorstores_faiss`, a name that didn't exist.
**Fix:** `FaissIndex.build(chunks, embeddings)` and `.save(folder)` in `rag.py`, covered by a save-and-load test.

### 3. Passing the wrong object as the Bedrock client (lines 67, 73)
**Problem:** `client=Bedrock` passed LangChain's `Bedrock` *class*, not the boto3 client created on line 39 (`bedrock`).
**Fix:** The new model class creates its own client from the region setting, so there's no client to pass.

### 4. Claude 3 called through a class that doesn't support it (line 67)
**Problem:** LangChain's `Bedrock` class is for older text-completion models. Claude 3 and later only accept the chat (Messages) format, so LangChain refuses this combination with "Claude v3 models are not supported by this LLM". `maxTokens` was also not a parameter either model accepts (Llama, for example, expected `max_gen_len`).
**Fix:** `ChatBedrockConverse`, which uses Bedrock's Converse API. Converse gives every Bedrock model the same request format, so one class and one `max_tokens` setting work for both Claude and the second model (Amazon Nova).

### 5. Retired models (lines 40, 67, 73)
**Problem:** Claude 3 Sonnet is in Bedrock's Legacy state, and AWS listed its end-of-life dates as November 2026 (as of December 2026). Llama 2 is no longer listed among Bedrock's models. For embeddings, Titan Text Embeddings V2 is the newer version of the V1 model the notebook used, and AWS lists it as Active.
**Fix:** The defaults are now Claude Sonnet 4.6, Amazon Nova 2 Lite and Titan Text Embeddings V2, and each can be changed in `.env` without touching code. Newer Bedrock models must be called through an *inference profile*: the model ID with a geography prefix, such as `us.anthropic.claude-sonnet-5-5`.
**Note:** The second slot started as Llama 4 Maverick, but Bedrock marks it Legacy and only lets accounts that already use it keep calling it, so it moved to Amazon Nova 2 Lite. Claude Sonnet 5.5 was not enabled in my account, so Claude defaults to Sonnet 4.6, which is Active until at least February 2027. Keeping model IDs in config made both switches a one-line change.

### 6. Import paths that no longer exist (lines 22-35)
**Problem:** In LangChain 1.x, all of these fail: `langchain.embeddings`, `langchain.llms.bedrock`, `langchain.vectorstores`, `langchain.document_loaders`, `langchain.prompts` and `langchain.chains`. `RetrievalQA` now lives only in the legacy `langchain-classic` package. The `langchain-community` package, home of the FAISS and PDF-loader wrappers, has also been sunset and is no longer maintained.
**Fix:** The project now uses the maintained packages: `langchain-aws` (Bedrock), `langchain-openai` (Azure), `langchain-core` (prompts, documents) and `langchain-text-splitters`. For PDFs and FAISS, it calls `pypdf` and `faiss` directly, which takes a few lines each.

### 7. Loading the index failed (lines 124, 133)
**Problem:** Recent versions of `FAISS.load_local` refuse to load unless you pass `allow_dangerous_deserialization=True`, because LangChain stores part of the index as a pickle file, and loading a pickle can run arbitrary code.
**Fix:** The index is saved as two plain files instead: `index.faiss` (the vectors, FAISS's own format) and `chunks.json` (text and metadata). No pickle at all, so no flag and no risk.

### 8. Hard-coded path that ran on every click (line 49)
**Problem:** The module loaded every PDF from `a hard-coded local path` at import time. Streamlit re-runs the whole script on every interaction, so every click re-read all the PDFs. The result was never used, and line 53 read from a different folder (`Data`).
**Fix:** One configurable folder (`PDF_FOLDER`, default `data/`), read only when you click **Build / update index**.

## Part 2: Quality and design changes

### 9. Chunk size: 10,000 → 1,000 characters (line 56)
With 10,000-character chunks, each chunk covers several topics, so its embedding is a blur of all of them and search gets less precise. Three of them also sent around 7,500 tokens of mostly irrelevant text with every question, which costs more and gives the model more to get confused by.
Now chunks are 1,000 characters with 150 overlap, and the 4 best are sent (about 1,000 tokens). The overlap keeps a sentence that falls on a boundary whole in at least one chunk.

### 10. The prompt (lines 77-87)
**Problem:** It had typos ("usse atleast", "explaantions"), an unclosed `</context` tag, and contradictory instructions: "concise" but "at least 250 words". It also used the old `Human:/Assistant:` completion format.
**Fix:** A system message with clear rules plus a user message holding the excerpts and question. The rules:
- Answer only from the excerpts, and say "I couldn't find this in the provided documents" otherwise. This is the main defence against hallucination.
- Cite excerpts by number, such as [1].
- Write about 150-250 words.
- No diagnosis, treatment plans or personal doses.
- Point to emergency services for emergency symptoms.

### 11. Explicit retrieval instead of `RetrievalQA` (lines 93-104)
`RetrievalQA` hid what was happening and is now legacy. The new code does it in two visible steps, `retrieve()` and `generate_answer()`, about ten lines in total. That makes each step testable, and it lets **Compare all** search once and give every model the *same* passages, so differences in the answers come from the models, not from different retrieval.

### 12. Sources shown on the page (line 100)
The original asked for source documents (`return_source_documents=True`) but threw them away. Now each passage carries its file name and page number. The model cites passages by number, and a **Sources** panel shows where each one came from. For medical content, being able to check the source matters.

### 13. Safety for a medical app
There's a disclaimer at the top of the page, and the prompt rules above apply to every answer. `.gitignore` keeps your PDFs out of git, because medical books are usually copyrighted, and keeps `.env` out too, because it holds keys.

### 14. Robustness
- Empty questions are rejected before any model call.
- A missing index shows instructions instead of crashing.
- Model or AWS errors (wrong region, model not enabled, expired credentials) appear as a message on the page, not a Python traceback.
- The index and models are cached with `st.cache_resource`, so they load once instead of on every click.
- A new index replaces the old one only after it has been built successfully.
- Search checks that the question's embedding size matches the index. If you change embedding models, you get a "rebuild the index" message instead of a FAISS crash.
- PDF loading skips blank pages but keeps true page numbers, and finds `.PDF` files as well as `.pdf`.

### 15. Azure OpenAI as a third model (new)
If the three Azure settings are in `.env`, an **Ask Azure OpenAI** button appears. It uses Azure's v1 API through LangChain's `ChatOpenAI`, which is LangChain's recommended approach and needs no `api-version`.

### 16. Tests (new)
There are 26 pytest tests that run offline in a few seconds, using LangChain's fake embeddings and fake chat models. They cover:
- PDF loading (page numbers, blank pages, missing folders)
- Chunk sizes
- Index save and load, and search ordering
- Asking for more results than the index holds
- Embedding-size mismatch
- The exact prompt sent to the model
- Model configuration from environment variables
- The Streamlit UI itself: Streamlit's `AppTest` runs the app headlessly, builds an index, types a question, clicks buttons and checks the answers, sources and error messages.

## Known limitations and next steps
- No conversation memory: each question stands alone.
- Answers aren't streamed; they appear when complete.
- Indexing makes one embedding call per chunk, so large books take minutes. Parallel or batch embedding would speed this up.
- Scanned PDFs need OCR first.
- There is no evaluation set yet. Planned: a question set with known source pages, measuring whether the right page is in the top 4 and whether each answer is supported by its citations.
