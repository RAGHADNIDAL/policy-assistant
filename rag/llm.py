from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
from rag.retrieve import retrieve

model_name = "google/flan-t5-base"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

# ✅ FIX: use text-generation (compatible with your transformers)
llm = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer
)


def generate_answer(question):
    docs = retrieve(question)

    context = "\n\n".join([d["text"] for d in docs]) if docs else ""

    if not context.strip():
        return "I don't know"

    prompt = f"""
You are a strict company policy assistant.

RULES:
- Use ONLY the context below
- If answer is not in context, say "I don't know"
- Be short (1-2 sentences)

Context:
{context}

Question:
{question}

Answer:
"""

    output = llm(prompt, max_new_tokens=120)

    answer = output[0]["generated_text"].strip()

    if not answer:
        return "I don't know"

    return answer