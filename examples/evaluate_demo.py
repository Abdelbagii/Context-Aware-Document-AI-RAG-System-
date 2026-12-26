"""Run the actual local embedding, FAISS and generation path on synthetic data."""
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag import NOT_FOUND, Retriever, answer_question, local_generate, pdf_passages, EMBEDDING_MODEL, LOCAL_MODEL

path = Path(__file__).with_name("equipment-procedure.pdf")
retriever = Retriever(pdf_passages(path.read_bytes()))
cases = [
    ("How often should filter F-17 be inspected?", 1, "30 days"),
    ("Who approves the replacement budget?", None, None),
    ("At what pressure should readings be escalated?", 2, "45 kPa"),
]
results = []
for question, page, expected in cases:
    docs = retriever.search(question)
    answer = answer_question(question, docs, local_generate)
    passed = (answer.text == NOT_FOUND and not answer.pages) if page is None else (expected in answer.text and answer.pages == (page,))
    results.append({"question": question, "retrieved_pages": [p.page for p in docs], "answer": answer.text, "source_pages": list(answer.pages), "passed": passed})
    print(json.dumps(results[-1]), flush=True)
print(json.dumps({"embedding_model": EMBEDDING_MODEL, "generation_model": LOCAL_MODEL, "cases": results}, indent=2))
assert all(r["passed"] for r in results), "Local answer regression failed"
assert results[0]["retrieved_pages"][0] == 1, "F-17 top result should be page 1"
assert results[2]["retrieved_pages"][0] == 2, "Pressure top result should be page 2"
