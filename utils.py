import json
import os
import re

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


def extract_pdfs(pdf_sources: list) -> list[Document]:
    """Extract text from uploaded Streamlit files or local file paths into Documents."""
    docs: list[Document] = []
    for src in pdf_sources:
        name = getattr(src, "name", None) or os.path.basename(str(src))
        reader = PdfReader(src)
        pages_text = [page.extract_text() or "" for page in reader.pages]
        full_text = "\n".join(p.strip() for p in pages_text if p.strip())
        if full_text:
            docs.append(Document(page_content=full_text, metadata={"source": name}))
    return docs


def build_rag_index(docs: list[Document], chunk_size: int = 1000, chunk_overlap: int = 150) -> FAISS:
    """Chunk Documents and index them locally using FastEmbed + FAISS."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(docs)
    embeddings = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    return FAISS.from_documents(chunks, embeddings)


def build_llm(provider: str, model_name: str, temperature: float, base_url: str, api_key: str = ""):
    """Instantiate the selected LangChain chat model."""
    if provider == "Ollama (Local / Remote)":
        return ChatOllama(model=model_name, temperature=temperature, base_url=base_url)
    return ChatOpenAI(model=model_name, temperature=temperature, api_key=api_key, base_url=base_url or None)


def _parse_mcq_json(raw_text: str) -> list[dict]:
    """Extract a JSON list of MCQ dicts from LLM output robustly."""
    match = re.search(r"\[.*\]", raw_text, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            if isinstance(data, list):
                return [item for item in data if isinstance(item, dict) and "question" in item]
        except json.JSONDecodeError:
            pass
    obj_match = re.search(r"\{.*\}", raw_text, re.DOTALL)
    if obj_match:
        try:
            obj = json.loads(obj_match.group(0))
            if isinstance(obj, dict) and "questions" in obj and isinstance(obj["questions"], list):
                return obj["questions"]
            if isinstance(obj, dict) and "question" in obj:
                return [obj]
        except json.JSONDecodeError:
            pass
    raise ValueError("Could not parse valid MCQ JSON from model response.")


def generate_mcqs(
    vector_store: FAISS,
    topic: str,
    num_questions: int,
    difficulty: str,
    llm,
) -> tuple[list[dict], list[Document]]:
    """Retrieve relevant PDF chunks and generate structured MCQs."""
    relevant_docs = vector_store.similarity_search(topic, k=4)
    context = "\n\n---\n\n".join(
        f"[{d.metadata.get('source', 'Doc')}]\n{d.page_content}" for d in relevant_docs
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are an expert quiz creator. Using ONLY the context provided, generate "
                "{num_questions} {difficulty}-level multiple-choice questions about '{topic}'.\n"
                "Return ONLY a valid JSON array (no markdown fences, no extra commentary) where each "
                "element has exactly these keys:\n"
                '- "question": string\n'
                '- "options": list of 4 distinct option strings\n'
                '- "answer": string matching one of the 4 options exactly\n'
                '- "explanation": short 1-sentence explanation grounded in the context',
            ),
            ("human", "Context:\n{context}"),
        ]
    )
    raw = (prompt | llm | StrOutputParser()).invoke(
        {
            "num_questions": num_questions,
            "difficulty": difficulty,
            "topic": topic,
            "context": context,
        }
    )
    return _parse_mcq_json(raw), relevant_docs
