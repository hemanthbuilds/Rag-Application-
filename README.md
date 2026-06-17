# 📄 Enterprise Document Q&A — RAG Pipeline

A production-grade Retrieval Augmented Generation (RAG) app that lets you upload any PDF and ask questions about it using AI.

## 🚀 Features
- Upload any PDF document
- Hybrid search (BM25 + Semantic) for accurate retrieval
- Powered by OpenAI GPT-4o-mini + LangChain + ChromaDB
- Clean Streamlit UI

## 🛠️ Tech Stack
- **LangChain** — RAG orchestration
- **ChromaDB** — Vector database
- **BM25** — Keyword search
- **OpenAI** — Embeddings + LLM
- **Streamlit** — UI

## ⚙️ Setup
1. Clone the repo
2. Create virtual environment: `python3.11 -m venv venv`
3. Activate: `source venv/bin/activate`
4. Install: `pip install -r requirements.txt`
5. Create `.env` file and add `OPENAI_API_KEY=your-key`
6. Run: `streamlit run app.py`