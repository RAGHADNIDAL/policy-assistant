from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
from rag.retrieve import retrieve

model_name = "google/flan-t5-base"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

llm = pipeline(
    "text2text-generation",
    model=model,
    tokenizer=tokenizer
)

def generate_answer(question):
    docs = retrieve(question)

    context = "\n\n".join(docs)

    if not context.strip():
        return "I don't know"

    prompt = f"""
You are a strict company policy assistant.

RULES:
- Use ONLY the context below
- If answer is not in context, say "I don't know"
- Be short (1-3 sentences)

Context:
{context}

Question:
{question}

Answer:
"""

    output = llm(prompt, max_new_tokens=120)

    answer = output[0]["generated_text"]

    
    if "Answer:" in answer:
        answer = answer.split("Answer:")[-1]

    return answer.strip()