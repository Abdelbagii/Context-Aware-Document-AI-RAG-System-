# Recruiter walkthrough (no sign-in or installation to read)

This is a real run of the local PDF RAG prototype on December 26, 2026. All document content is synthetic. [Download the actual test PDF](../examples/equipment-procedure.pdf) or read the summarized sample below.

## 1. Load the document
The app extracts page text, embeds it locally, and builds a FAISS index.

| Page | Selected fixture text |
|---|---|
| 1 | Inspect filter F-17 every 30 days. |
| 2 | Escalate pressure above 45 kPa to the duty supervisor. |
| 3 | Inspect filter F-71 every 90 days. |

The third page is a deliberate near-match; it is not another instruction for F-17.

## 2. Ask three questions
Actual CPU-local evaluation using all-MiniLM-L6-v2, deepset/minilm-uncased-squad2 and Qwen2.5-0.5B-Instruct:

| Question | Retrieved pages (rank order) | Returned answer | Citation |
|---|---|---|---|
| How often should filter F-17 be inspected? | 1, 3, 2 | every 30 days | Page 1 |
| Who approves the replacement budget? | 3, 2, 1 | Not stated in the retrieved document passages. | None |
| At what pressure should readings be escalated? | 2, 1, 3 | above 45 kPa | Page 2 |

All three checks passed; both answerable questions retrieved their correct source page first. Eight unit tests also passed. No API key was used.

## 3. What changed and why
The original hosted model had no listed Hugging Face inference provider. A local generation backend and a configurable hosted backend replace that dependency. Page numbers travel with the text.

An early test also exposed an important failure: without an independent answerability check, the small generative model proposed the duty supervisor for the budget question even though that person was mentioned only for pressure escalation. The revised pipeline uses a local SQuAD2 extractive QA model to reject passages with no supported answer and checks that the generated quote includes the independently extracted answer span. The table above shows results after that fix. This is a three-case smoke test, not a general accuracy claim.

## 4. Reproduce
Follow the [setup instructions](../README.md) and run `python examples/evaluate_demo.py`. The Streamlit app opens the sample by default; choose **Local model (no API key)** and click **Search** after entering a question. You can optionally use Retrieval only to inspect sources. Hosted generation is configurable, but was not called with a live token during verification.
