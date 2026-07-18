import json
from rag.llm import generate_answer

with open("eval/questions.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        data = json.loads(line)

        result = generate_answer(data["question"])

        print("Question:", data["question"])
        print("Category:", data["category"])
        print("Answer:", result["answer"])
        print("Sources:", result["sources"])
        print("-" * 50)