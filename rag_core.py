
import os
from dotenv import load_dotenv
import os

load_dotenv()  

api_key = os.getenv("GROQ_API_KEY")
import os
import tempfile
from typing import List, Tuple

import faiss
import pandas as pd
from groq import Groq
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
import docx
from pptx import Presentation
from fpdf import FPDF
EDUCATION_LEVELS = [
    "Primary school",
    "High school",
    "Undergraduate",
    "Graduate",
]

# Embedding model (public, no HF token required)
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
print(f"Loading embedding model: {EMBEDDING_MODEL_NAME}")
embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
embedding_dim = embedding_model.get_sentence_embedding_dimension()

# In-memory FAISS index and data
faiss_index = None
stored_chunks: List[str] = []
stored_metadata: List[dict] = []


def get_groq() -> Groq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set in environment variables.")
    return Groq(api_key=api_key)




def extract_pdf(path: str) -> str:
    text = []
    with open(path, "rb") as f:
        reader = PdfReader(f)
        for page in reader.pages:
            page_text = page.extract_text() or ""
            text.append(page_text)
    return "\n".join(text)


def extract_docx(path: str) -> str:
    document = docx.Document(path)
    return "\n".join(p.text for p in document.paragraphs if p.text.strip())


def extract_pptx(path: str) -> str:
    pres = Presentation(path)
    texts = []
    for slide in pres.slides:
        for shape in slide.shapes:
            if hasattr(shape, "text"):
                t = shape.text.strip()
                if t:
                    texts.append(t)
    return "\n".join(texts)


def extract_spreadsheet(path: str, ext: str) -> str:
    if ext == ".csv":
        df = pd.read_csv(path)
    else:
        df = pd.read_excel(path)
    return df.to_string(index=False)


def extract_txt(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def extract_text(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext == ".pdf":
            return extract_pdf(path)
        if ext == ".docx":
            return extract_docx(path)
        if ext in [".pptx", ".ppt"]:
            return extract_pptx(path)
        if ext in [".csv", ".xls", ".xlsx"]:
            return extract_spreadsheet(path, ext)
        return extract_txt(path)
    except Exception as e:
        print(f"[extract_text] Error reading {path}: {e}")
        return ""
# Chunking


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    text = " ".join(text.split())  # normalize whitespace
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
        if start < 0:
            start = 0
    return chunks

# Building FAISS index


def build_index():
    global faiss_index
    if not stored_chunks:
        raise ValueError("No chunks available to build FAISS index.")
    print(f"Building FAISS index with {len(stored_chunks)} chunks...")
    embeddings = embedding_model.encode(stored_chunks, convert_to_numpy=True).astype("float32")
    index = faiss.IndexFlatL2(embedding_dim)
    index.add(embeddings)
    faiss_index = index
    print("FAISS index built.")




def process_files(file_paths: List[str]) -> str:
    """
    file_paths: list of absolute or relative paths on disk.
    Returns a human-readable status string.
    """
    global stored_chunks, stored_metadata

    stored_chunks = []
    stored_metadata = []

    processed_files = 0
    for path in file_paths:
        text = extract_text(path)
        if not text.strip():
            print(f"[process_files] No text extracted from {path}, skipping.")
            continue

        chunks = chunk_text(text, chunk_size=1000, overlap=200)
        for c in chunks:
            stored_chunks.append(c)
            stored_metadata.append({"source": os.path.basename(path)})
        processed_files += 1

    if not stored_chunks:
        return "❗ No usable text was extracted from the uploaded files."

    build_index()
    return f"✅ Processed {processed_files} file(s). Created {len(stored_chunks)} chunks and built the FAISS index."



# Retrieval
# -----------------------------

def retrieve_context(query: str, top_k: int = 6) -> str:
    if faiss_index is None or not stored_chunks:
        return ""

    q_emb = embedding_model.encode([query], convert_to_numpy=True).astype("float32")
    distances, indices = faiss_index.search(q_emb, top_k)

    valid_idxs = [i for i in indices[0] if 0 <= i < len(stored_chunks)]
    contexts = [stored_chunks[i] for i in valid_idxs]
    return "\n\n---\n\n".join(contexts)


# Answering


def answer_question(question: str, level: str) -> str:
    if not question.strip():
        return "❗ Please enter a question."

    context = retrieve_context(question)
    if not context.strip():
        return "❗ No relevant information found in the indexed documents."

    client = get_groq()

    system_prompt = f"""
You are an AI tutor for a student at the level: {level}.

Rules:
- Use language and depth appropriate for this level.
- Explain clearly and step-by-step.
- Only use the provided context from the student's documents.
- If the answer is not in the context, say you don't know based on the documents.
"""

    completion = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "Context:\n" + context},
            {"role": "user", "content": "Question: " + question},
        ],
        max_tokens=600,
        temperature=0.3,
    )

    return completion.choices[0].message.content

# Summarization + PDF


def summarize_topic(topic: str, level: str) -> str:
    if not topic.strip():
        return "❗ Please enter a topic."

    context = retrieve_context(topic)
    if not context.strip():
        return "❗ No relevant information found in the indexed documents."

    client = get_groq()

    system_prompt = f"""
You summarize study material for a {level} student.

Rules:
- Use simple, clear language appropriate for the level.
- Only use the provided context from the documents.
- Summarize in 2–4 short paragraphs or bullet points.
"""

    completion = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "Context:\n" + context},
            {"role": "user", "content": "Topic: " + topic},
        ],
        max_tokens=600,
        temperature=0.3,
    )

    return completion.choices[0].message.content


def generate_pdf(summary: str, topic: str) -> str:
    """
    Generates a PDF file with the given summary and topic.
    Returns the path to the temporary PDF file.
    """
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Arial", "B", 14)
    pdf.multi_cell(0, 10, f"Summary: {topic}")
    pdf.ln(4)
    pdf.set_font("Arial", "", 12)
    pdf.multi_cell(0, 8, summary)

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    tmp_path = tmp.name
    tmp.close()

    pdf.output(tmp_path)
    return tmp_path
