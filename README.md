# RAG Quiz MCQ Creator (FAISS + FastEmbed + LangChain + Streamlit)

Turns any PDF documents into an interactive multiple-choice quiz using **RAG (FAISS + FastEmbed)** and structured JSON generation.

## Features
- Upload PDFs or use the included sample PDFs (`docs/`)
- Local vector indexing with `FastEmbedEmbeddings` + `FAISS` (no Pinecone or embedding API key required)
- Generates structured MCQs with 4 options, answer key, and explanations
- Built-in interactive quiz taker with instant scoring and JSON export

## Run Locally
```bash
ollama pull qwen2.5:1.5b
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
