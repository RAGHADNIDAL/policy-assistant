from fastapi import FastAPI
from pydantic import BaseModel
from rag.llm import generate_answer

app = FastAPI()


class QueryRequest(BaseModel):
    question: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/query")
def query(request: QueryRequest):

    result = generate_answer(request.question)

    return {
        "question": request.question,
        "answer": result["answer"],
        "sources": result["sources"]
    }