from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from rag.retrieve import retrieve

model_name = "google/flan-t5-base"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)


def generate_answer(question):
    try:
        docs = retrieve(question)

        # No relevant documents found
        if not docs:
            return {
                "answer": "I don't know",
                "sources": []
            }

        # Build context
        context_parts = []
        for d in docs:
            if isinstance(d, dict):
                context_parts.append(d.get("text", ""))
            else:
                context_parts.append(str(d))

        context = "\n\n".join(context_parts).strip()

        print("=== CONTEXT SENT TO MODEL ===")
        print(context)
        print("==============================")


        if not context:
            return {
                "answer": "I don't know",
                "sources": []
            }

        prompt = f"""
You are a strict company policy assistant.

Rules:
- Use ONLY the context below
- If answer is not found, say: I don't know
- Answer in 1-2 short sentences only
- Pay close attention to specific terms in the question (e.g. "Express" vs "Standard" vs "International") — only use the row/section that matches the exact term asked about

Context:
{context}

Question:
{question}

Answer:
"""

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512
        )

        outputs = model.generate(
            **inputs,
            max_new_tokens=120
        )

        answer = tokenizer.decode(
            outputs[0],
            skip_special_tokens=True
        ).strip()

        if not answer:
            return {
                "answer": "I don't know",
                "sources": []
            }

        # Collect unique source files
        sources = []
        for d in docs:
            if isinstance(d, dict):
                src = d.get("source")
                if src and src not in sources:
                    sources.append(src)

        return {
            "answer": answer,
            "sources": sources
        }

    except Exception:
        return {
            "answer": "I don't know",
            "sources": []
        }