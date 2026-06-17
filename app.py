import streamlit as st
import tempfile
import os
from rag_pipeline import load_pdf, create_vectorstore, answer_question

st.set_page_config(page_title="Document Q&A", page_icon="📄")
st.title("📄 Enterprise Document Q&A")
st.write("Upload a PDF and ask questions about it!")

# Sidebar info only
with st.sidebar:
    st.header("ℹ️ About")
    st.markdown("**How it works:**")
    st.markdown("1. Upload a PDF")
    st.markdown("2. Ask any question")
    st.markdown("3. Get AI-powered answers!")
    st.markdown("---")
    st.markdown("Powered by **OpenAI + LangChain + ChromaDB**")

# Main area
uploaded_file = st.file_uploader("Upload your PDF", type="pdf")

if uploaded_file:
    with st.spinner("Reading and processing PDF..."):
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        # Load and index the PDF
        chunks = load_pdf(tmp_path)
        vectorstore = create_vectorstore(chunks)
        os.unlink(tmp_path)

    st.success(f"✅ PDF processed! {len(chunks)} chunks indexed.")

    # Question input
    question = st.text_input("💬 Ask a question about your document:")

    if question:
        with st.spinner("Finding answer..."):
            answer = answer_question(vectorstore, question)
        st.markdown("### 💡 Answer")
        st.write(answer)
else:
    st.info("👈 Please upload a PDF to get started.")