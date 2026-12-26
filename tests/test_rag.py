from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from pypdf import PdfWriter
from rag import (NOT_FOUND, Answer, Passage, Retriever, answer_question,
                 checked_answer, hosted_generate, pdf_passages)

SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "equipment-procedure.pdf"


def test_sample_pdf_has_three_independent_pages():
    passages = pdf_passages(SAMPLE.read_bytes())
    assert [p.page for p in passages] == [1, 2, 3]
    assert "F-17 every 30 days" in passages[0].text
    assert "above 45 kPa" in passages[1].text
    assert "F-71 every 90 days" in passages[2].text


def test_empty_pdf_reports_missing_text():
    stream = BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(100, 100)
    writer.write(stream)
    with pytest.raises(ValueError, match="No selectable text"):
        pdf_passages(stream.getvalue())


class StubEmbedder:
    """No network/model download for unit tests; real embeddings in the smoke test."""
    def encode(self, texts, **kwargs):
        return np.array([[float("F-17" in t), float("F-71" in t), float("45 kPa" in t)] for t in texts])


def test_faiss_retrieval_top_page_and_small_index():
    one = Passage(1, "F-17 every 30 days.")
    two = Passage(3, "F-71 every 90 days.")
    retriever = Retriever([two, one], StubEmbedder())
    assert retriever.search("F-17?", 3) == [one, two]


def test_answer_checks_exact_quote_and_source_page():
    passages = [Passage(1, "Inspect filter F-17 every 30 days."), Passage(3, "Inspect F-71 every 90 days.")]
    assert checked_answer("Inspect filter F-17 every 30 days.", passages) == Answer("Inspect filter F-17 every 30 days.", (1,))
    assert checked_answer("Inspect F-17 every 90 days.", passages) == Answer(NOT_FOUND, ())
    assert checked_answer("NOT_FOUND", passages) == Answer(NOT_FOUND, ())


def test_generation_receives_retrieved_passages_and_question():
    passages = [Passage(2, "Escalate pressure above 45 kPa to the duty supervisor.")]
    def mock_generate(messages):
        assert "[Page 2]" in messages[1]["content"]
        assert "When do I escalate?" in messages[1]["content"]
        return passages[0].text
    assert answer_question("When do I escalate?", passages, mock_generate, lambda q, p: [(p[0], "above 45 kPa")]).pages == (2,)


def test_hosted_backend_uses_config_and_not_hardcoded_model():
    with patch("huggingface_hub.InferenceClient") as cls:
        cls.return_value.chat_completion.return_value.choices[0].message.content = "NOT_FOUND"
        assert hosted_generate([{"role": "user", "content": "Test"}], "configured/model", "demo-token", "auto") == "NOT_FOUND"
        cls.assert_called_once_with(model="configured/model", token="demo-token", provider="auto", timeout=60)


def test_answerability_gate_abstains_without_calling_generator():
    def forbidden(_):
        pytest.fail("Generator should not be called without supported evidence")
    assert answer_question("Who approves budgets?", [Passage(2, "Duty supervisor")],
                           forbidden, lambda q, p: []) == Answer(NOT_FOUND, ())


def test_quote_must_match_independent_answer_span():
    p = Passage(1, "Inspect F-17 every 30 days. Record condition.")
    assert answer_question("How often?", [p], lambda m: "Record condition.",
                           lambda q, ps: [(p, "every 30 days")]) == Answer(NOT_FOUND, ())
    assert checked_answer("Every 30 days.", [p]) == Answer("every 30 days.", (1,))
