import os
import chromadb
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader

model = SentenceTransformer("all-MiniLM-L6-v2")

client = chromadb.PersistentClient(path="./vector_db")
collection = client.get_or_create_collection("policies")


def load_file(path):
    if path.endswith(".pdf"):
        reader = PdfReader(path)
        return "\n".join([p.extract_text() or "" for p in reader.pages])
    else:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()


def chunk(text, size=500, overlap=100):
    chunks = []
    for i in range(0, len(text), size - overlap):
        chunks.append(text[i:i + size])
    return chunks


def ingest():
    folder = "data/policies"

    for file in os.listdir(folder):
        path = os.path.join(folder, file)

        text = load_file(path)
        chunks = chunk(text)

        for i, c in enumerate(chunks):
            emb = model.encode(c).tolist()

            collection.add(
                documents=[c],
                embeddings=[emb],
                ids=[f"{file}_{i}"],
                metadatas=[{"source": file}]  
            )

    print("INGESTION DONE...")

if __name__ == "__main__":
    ingest()