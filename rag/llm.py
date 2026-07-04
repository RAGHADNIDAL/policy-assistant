from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from rag.retrieve import retrieve

model_name = "google/flan-t5-base"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)



def generate_answer(question):
    try:
        docs = retrieve(question)

        
        if not docs:
            return "I don't know"

        
        context_parts = []
        for d in docs:
            if isinstance(d, dict):
                context_parts.append(d.get("text", ""))
            else:
                context_parts.append(str(d))

        context = "\n\n".join(context_parts).strip()

        if not context:
            return "I don't know"

        prompt = f"""
You are a strict company policy assistant.

Rules:
- Use ONLY the context below
- If answer is not found, say: I don't know
- Answer in 1-2 short sentences only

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

        answer = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

        
        if not answer:
            return "I don't know"

        return answer

    except Exception as e:
      
        return "I don't know"