"""Optional real Streamlit interaction test (downloads public models if needed)."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from streamlit.testing.v1 import AppTest
from rag import NOT_FOUND

app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=180).run()
assert not app.exception and not app.error, "App failed during initial indexing"
assert app.success
next(w for w in app.text_input if w.label.startswith("Ask a question")).set_value("How often should filter F-17 be inspected?")
next(w for w in app.button if w.label == "Search").click().run()
assert not app.exception and not app.error, "App failed during answer generation"
assert any("30 days" in m.value for m in app.markdown)
assert any("Source page(s): 1" in c.value for c in app.caption)
next(w for w in app.text_input if w.label.startswith("Ask a question")).set_value("Who approves the replacement budget?")
next(w for w in app.button if w.label == "Search").click().run()
assert not app.exception and not app.error
assert any(NOT_FOUND in m.value for m in app.markdown)
print("Streamlit sample question, cited answer and abstention passed.")
