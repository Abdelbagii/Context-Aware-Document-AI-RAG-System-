# Context-Aware Document AI (RAG System)

A local-first PDF question-answering prototype. It extracts page-aware text, embeds passages with all-MiniLM-L6-v2, searches a FAISS vector index, screens passages for answerability with a local extractive QA model, and uses a configurable language model to answer from that evidence. Answers are constrained to exact quotations, with source page numbers and retrieved passages shown for inspection.

## Quick start (no account needed)

Python 3.10–3.12 recommended. On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On macOS or Linux, activate the virtual environment with `source .venv/bin/activate` and use `python -m pip` and `python -m streamlit run app.py` (on Linux CPU-only machines, the CPU Torch wheel is recommended). First use downloads the public embedding model, MiniLM SQuAD2 answerability model and small Qwen2.5-0.5B-Instruct model. Subsequent runs use the local cache. No API token or paid service is required for local inference. CPU inference can be slow.

## Backends

- **Local model (default):** Transformers, Qwen2.5-0.5B-Instruct. Model ID is configurable; choose a compatible causal chat model with a chat template and enough memory. Documents and queries stay local.
- **Hugging Face Inference Providers:** provide your own token and a currently served chat model ID and provider. The default Qwen/Qwen2.5-72B-Instruct was listed under a live conversational provider on December 26, 2026; availability, account access and pricing may change. The former Qwen2.5-1.5B-Instruct default had no provider. Only selected passages and the question are sent to the provider, which may charge for usage. Never commit a token. Hosted inference was not called in the verification.
- **Retrieval only:** view the ranked passages without generating an answer, useful when a model or token is unavailable.

## Try the sample

The included [synthetic equipment procedure](examples/equipment-procedure.pdf) is preselected. No private documents are needed. Use the search form and inspect the answer and source pages. See the [verified walkthrough](docs/walkthrough.md) for example outputs.

## Architecture

```mermaid
flowchart LR
    PDF --> P[Page-aware extraction / chunks]
    P --> E[MiniLM embeddings]
    E --> I[FAISS index]
    Q[Question] --> I
    I --> C[Top 3 passages with pages]
    C --> A[Local extractive answerability check]
    A --> G[Local or configurable hosted LLM]
    G --> V[Quote and answer-span validation]
    V --> U[Answer and source pages]
    C --> U
```

## Tests

```bash
python -m pip install pytest
python -m pytest -q
python examples/evaluate_demo.py
python examples/smoke_ui.py
```

The unit tests use a stub embedder and mock hosted call; evaluation uses actual local embeddings, FAISS and generation. The UI smoke test uses the Streamlit test runner. The tiny synthetic sample verifies behavior, not general accuracy.

## Limitations

This is an English, text-based PDF prototype (20 MB limit). Scanned PDFs need OCR. Retrieval may miss relevant information and a model may pick an irrelevant but valid quote. An independent SQuAD2 extractive QA model screens passages using a heuristic 0.35 confidence threshold and permits abstention; it is not calibrated on this sample. Quote checking also requires the returned text to contain the extracted answer span. These checks can reject valid paraphrases and can still accept an irrelevant quote; they do not prove correctness or prevent every hallucination. An abstention means the retrieved evidence did not support a verified quote, not that a fact is necessarily absent from the full file. Local mode keeps documents on the machine, while hosted mode sends retrieved excerpts to a third party. Treat untrusted documents as data, not instructions.
