import hashlib
from pathlib import Path
import streamlit as st
from rag import (
    HOSTED_MODEL, LOCAL_MODEL, Retriever, answer_question,
    hosted_generate, local_generate, pdf_passages,
)

st.set_page_config(page_title="Document AI", page_icon="📄")
st.title("Context-Aware Document AI")
st.caption("Retrieve evidence from a PDF, generate an answer, and inspect its source page.")

with st.sidebar:
    st.header("Settings")
    backend = st.selectbox("Answer backend", ["Local model (no API key)", "Hugging Face Inference Providers", "Retrieval only"])
    token = ""
    if backend == "Local model (no API key)":
        model = st.text_input("Local model ID", LOCAL_MODEL)
        st.caption("Runs on this computer. First use downloads public model weights, including the answerability checker.")
    elif backend == "Hugging Face Inference Providers":
        model = st.text_input("Hosted model ID", HOSTED_MODEL)
        provider = st.text_input("Provider", "auto")
        token = st.text_input("Hugging Face API token", type="password")
        st.warning("Only retrieved passages and your question are sent to the selected provider. Provider usage may incur charges. Use non-sensitive documents.")
    else:
        st.caption("Inspect the retrieved passages without generating an answer.")

use_sample = st.checkbox("Use the included synthetic equipment procedure", value=True)
file = None if use_sample else st.file_uploader("Upload a text-based PDF", type=["pdf"])
if use_sample or file is not None:
    data = (Path(__file__).parent / "examples" / "equipment-procedure.pdf").read_bytes() if use_sample else file.getvalue()
    if use_sample:
        st.download_button("Download sample PDF", data, file_name="equipment-procedure.pdf", mime="application/pdf")
    fingerprint = hashlib.sha256(data).hexdigest()
    try:
        if st.session_state.get("document_hash") != fingerprint:
            with st.spinner("Extracting pages and building a local FAISS index..."):
                st.session_state["retriever"] = Retriever(pdf_passages(data))
                st.session_state["document_hash"] = fingerprint
        retriever = st.session_state["retriever"]
        st.success(f"Document ready: {len(retriever.passages)} searchable passage(s).")
    except Exception:
        st.error("Could not index this PDF. Check that it contains selectable text and that model downloads are available.")
        st.stop()
    if use_sample:
        st.caption("Try: How often should filter F-17 be inspected? Or: Who approves the replacement budget?")
    with st.form("qa"):
        question = st.text_input("Ask a question about your document:")
        submitted = st.form_submit_button("Search")
    if submitted and question.strip():
        with st.spinner("Retrieving evidence..."):
            docs = retriever.search(question)
        st.subheader("Retrieved evidence")
        for passage in docs:
            with st.expander(f"Page {passage.page}", expanded=True):
                st.write(passage.text)
        if backend != "Retrieval only":
            if backend == "Hugging Face Inference Providers" and not token:
                st.info("Enter a token to generate a hosted answer. Evidence is already available above.")
            else:
                try:
                    generate = (lambda messages: local_generate(messages, model)) if backend == "Local model (no API key)" else (lambda messages: hosted_generate(messages, model, token, provider))
                    with st.spinner("Generating an evidence-checked answer..."):
                        answer = answer_question(question, docs, generate)
                    st.subheader("Answer")
                    st.write(answer.text)
                    if answer.pages:
                        st.caption("Source page(s): " + ", ".join(map(str, answer.pages)))
                    st.caption("Source-quote checking helps ground the answer but does not guarantee that the quote is relevant or complete.")
                except Exception:
                    st.error("Generation failed. Check the model ID, provider/token, or local model download. Retrieved evidence is still available; try Retrieval only mode.")
