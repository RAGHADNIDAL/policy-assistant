from fastapi import FastAPI
from rag.llm import generate_answer

app = FastAPI()

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/query")
def query(q: str):
    answer = generate_answer(q)

    return {
        "question": q,
        "answer": answer,
        "sources": []  
    }