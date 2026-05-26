# Context-Aware Document AI (RAG System) 📄🧠

An end-to-end Retrieval-Augmented Generation (RAG) web application that allows users to upload PDF documents and chat with their content using natural language. 

Built as a lightweight, local alternative to standard LLM interfaces, this app ensures context-specific answers without hallucinations by retrieving exact text chunks from the uploaded document before generating a response.

## 🚀 Tech Stack
* **Language:** Python
* **Frontend:** Streamlit
* **LLM:** Qwen 2.5 (1.5B Instruct) via Hugging Face API
* **Embeddings:** all-MiniLM-L6-v2 (Sentence Transformers)
* **Vector Database:** FAISS (Facebook AI Similarity Search)
* **Text Processing:** PyPDF2, LangChain Text Splitters

## 🧠 How it Works
1. **Document Parsing:** Extracts raw text from user-uploaded PDFs.
2. **Chunking:** Splits the text into overlapping 1000-character chunks to maintain context.
3. **Embedding:** Converts text chunks into high-dimensional vectors.
4. **Vector Search:** Uses FAISS to find the top 3 most mathematically relevant chunks to the user's query.
5. **Generation:** Injects the retrieved context into a strict prompt and queries the Qwen LLM for a final, accurate answer.



