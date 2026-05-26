import streamlit as st
import PyPDF2
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from huggingface_hub import InferenceClient

st.set_page_config(page_title="Document AI", page_icon="📄")

with st.sidebar:
    st.header("Settings")
    hf_api_key = st.text_input("HuggingFace API Token", type="password")
    st.markdown("[Get a free token here](https://huggingface.co/settings/tokens)")

st.title("Context-Aware Document AI")
uploaded_file = st.file_uploader("Upload your PDF here", type=["pdf"])

if uploaded_file is not None and hf_api_key:
    
    pdf_reader = PyPDF2.PdfReader(uploaded_file)
    extracted_text = ""
    for page in pdf_reader.pages:
        extracted_text += page.extract_text()
        
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_text(extracted_text)
    
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_store = FAISS.from_texts(chunks, embeddings)
    st.success("Document processed and ready!")
    
    user_question = st.text_input("Ask a question about your document:")
    
    if user_question:
        with st.spinner("Searching document and generating answer..."):
            docs = vector_store.similarity_search(user_question, k=3)
            context = "\n\n".join([doc.page_content for doc in docs])
            
            prompt = f"""Use the following pieces of context to answer the question at the end. 
            If you don't know the answer, just say that you don't know, don't try to make up an answer.

            Context:
            {context}

            Question: {user_question}"""
            
            client = InferenceClient(
                model="Qwen/Qwen2.5-1.5B-Instruct", 
                token=hf_api_key
            )
            
            response = client.chat_completion(
                messages=[{"role": "user", "content": prompt}], 
                max_tokens=512,
                temperature=0.3
            )
            
            st.write("### Answer:")
            st.write(response.choices[0].message.content)
            
elif uploaded_file is not None and not hf_api_key:
    st.warning("Please enter your HuggingFace API Token in the sidebar to continue.")