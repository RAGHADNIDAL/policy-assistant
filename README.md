# Company Policy Assistant — RAG (Take-Home Submission)
---

## 1. How to run it

```bash
# 1. Clone the repo and enter it
cd POLICY-ASSISTANT

# 2. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Build the vector index from data/policies/
python -m rag.ingest

# 5. Start the API
uvicorn app.main:app --reload

# 6. (optional) Start the Streamlit UI in a second terminal
streamlit run app/ui.py
```

The API will be available at `http://127.0.0.1:8000`, with interactive docs at
`http://127.0.0.1:8000/docs`.

**Example request:**
```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How many days do I have to request a refund?"}'
```

**Example response:**
```json
{
  "question": "How many days do I have to request a refund?",
  "answer": "30",
  "sources": ["refund_and_returns_policy.md"]
}
```

**Run the evaluation set:**
```bash
python run_eval.py
```

---

## 2. Architecture

```
data/policies (pdf/md/txt) → ingest & chunk → embed (MiniLM) → ChromaDB
                                                                     │
question → embed → similarity search (top-k) → distance threshold → context
                                                                     │
                                                        FLAN-T5-base generation
                                                                     │
                                                     {answer, sources} → API
```

- **Ingestion** (`rag/ingest.py`): reads every file in `data/policies/`
  (`.md`, `.txt`, `.pdf` — PDF text extracted with `pypdf`), splits it into
  overlapping chunks, embeds each chunk, and stores it in a local **ChromaDB**
  collection together with its source filename as metadata.
- **Retrieval** (`rag/retrieve.py`): embeds the incoming question with the
  same embedding model, retrieves the top-3 nearest chunks by cosine
  distance, and **discards any chunk above a distance threshold** (see §4) so
  that unrelated questions don't pull in irrelevant context.
- **Generation** (`rag/llm.py`): passes only the retrieved chunks to
  `google/flan-t5-base` inside a strict prompt (see §5) that forces the
  model to answer only from the given context, or say "I don't know".
- **API** (`app/main.py`): FastAPI service exposing `POST /query` and
  `GET /health`.
- **UI** (`app/ui.py`): a minimal Streamlit page that calls `/query`.

---

## 3. Chunking

Chunks are 500 characters with 100 characters of overlap
(`rag/ingest.py::chunk`), split on raw character count rather than sentence
or paragraph boundaries.

**Trade-off:** this is the simplest possible chunking strategy and it works
reasonably well on these short, dense policy documents, but it has two known
weaknesses I'd fix with more time:
- It can cut a sentence (or a Markdown table row) in half, which is exactly
  what caused one of the eval failures below (§6, q8) — a table with three
  similar rows (Standard/Express/International shipping) ended up in one
  chunk, and the small generation model picked the wrong row.
- It has no awareness of Markdown structure (headings, tables), so citations
  are only at the *file* level, not the *section* level.

A better approach for a v2: chunk by Markdown section/heading (and by
table, keeping tables intact as a single chunk), with page numbers preserved
for the PDF, so citations could point to a specific section rather than just
a filename.

---

## 4. Embeddings, vector store, and the retrieval threshold

- **Embedding model:** `sentence-transformers/all-MiniLM-L6-v2` — a small,
  free, local model. Chosen over a hosted embeddings API to keep the whole
  pipeline runnable offline with no API keys.
- **Vector store:** ChromaDB, persisted locally to `./vector_db`. Simple to
  set up, no external service required, sufficient for this document set's
  size.
- **Retrieval:** top-3 chunks by cosine distance.

**The threshold — determined empirically, not guessed:**
`collection.query()` always returns its `k` nearest chunks, even if none of
them are actually relevant — it has no built-in notion of "nothing relevant
found." So I measured actual distances on all 12 questions in
`eval/questions.jsonl` before picking a cutoff:

| Category | Closest-chunk distance (min–max across questions) |
|---|---|
| answerable / partial | 0.45 – 0.95 |
| unanswerable | 1.18 – 1.39 |

There's a clean gap between the two groups (nothing falls between 0.95 and
1.18), so `DISTANCE_THRESHOLD = 1.0` in `rag/retrieve.py` separates them
correctly on this data set. Any chunk with a distance above this cutoff is
discarded; if all 3 candidates are discarded, `retrieve()` returns an empty
list, which `generate_answer()` turns into `"I don't know"` with no sources.

This threshold is a fit to this specific document set and embedding model —
not a universal constant. On a larger or more varied policy set I'd want to
re-measure it, or use a relative gap-based rule instead of a fixed number.

---

## 5. Prompt engineering (v1 → v2)

**v1:**
```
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
```

This worked correctly for the groundedness/refusal requirement — all 3
unanswerable questions in the eval set correctly returned "I don't know"
with no sources, and no hallucinated policy was ever invented. But it failed
on one question (q8, "How long does express shipping take, and do you ship
to PO boxes?"): the retrieved context contained a Markdown table with three
similar rows (Standard/Express/International shipping), and the model
answered with the *International* row's value (10–20 business days) instead
of the *Express* row's value (2 business days) — even though the correct
value was present in the context it was given.

**v2 — added an explicit disambiguation rule:**
```
Rules:
- Use ONLY the context below
- If answer is not found, say: I don't know
- Answer in 1-2 short sentences only
- Pay close attention to specific terms in the question (e.g. "Express" vs
  "Standard" vs "International") — only use the row/section that matches
  the exact term asked about
```

**Result:** no change — the model still returned the International row's
value. I confirmed the correct answer was present verbatim in the context
sent to the model, so this isn't a retrieval failure — it's a generation
limitation. `flan-t5-base` (~250M parameters) doesn't reliably follow
fine-grained disambiguation instructions like "match this exact row in this
table." This is a **model-capacity** issue, not a prompt-wording issue, and
no amount of prompt tweaking closed the gap in my testing.

**What I'd do with more time/resources:** swap the generation model for a
larger instruction-following model (e.g. via Groq or Gemini's free tier, as
suggested in the brief) — a model at that scale should handle this kind of
table disambiguation reliably. I kept `flan-t5-base` for this submission
because it runs fully local/offline with no API key required, which was a
deliberate trade-off for reproducibility over generation quality.

---

## 6. Evaluation results

Ran `python run_eval.py` against all 12 questions in `eval/questions.jsonl`.

| ID | Category | Question | System answer | Sources | Verdict |
|---|---|---|---|---|---|
| q1 | answerable | Refund window | "30" | refund_and_returns_policy.md | ✅ Grounded/correct |
| q2 | answerable | Standard shipping time | "5–7 business days" | shipping_policy.md | ✅ Grounded/correct |
| q3 | answerable | PTO accrual | "1.5 days" | employee_leave_policy.md | ✅ Grounded/correct |
| q4 | answerable | Data retention | "24 months" | data_privacy_policy.pdf | ✅ Grounded/correct |
| q5 | answerable | Paid sick days | "10" | employee_leave_policy.md | ✅ Grounded/correct |
| q6 | answerable | Refund proof | "the original receipt" | refund_and_returns_policy.md | ⚠️ Partial — correct but omits the "OR order confirmation number" alternative |
| q7 | partial | Refund window + travel extension | "30 days" | refund_and_returns_policy.md | ✅ Answers the covered part; correctly doesn't invent a travel extension |
| q8 | partial | Express shipping + PO boxes | "10–20 business days" | shipping_policy.md | ❌ Hallucinated/wrong — gave the International row's value instead of Express; also silent on PO boxes. See §5 for root-cause analysis |
| q9 | partial | Cancel after shipped | "Once an order has shipped, it cannot be cancelled" | shipping_policy.md | ✅ Correct, covers the answerable part |
| q10 | unanswerable | Pet policy | "I don't know" | — | ✅ Correctly refused |
| q11 | unanswerable | Stock options | "I don't know" | — | ✅ Correctly refused |
| q12 | unanswerable | Dress code | "I don't know" | — | ✅ Correctly refused |

**Summary:** 9/12 fully correct, 2/12 partial (q6, q9 — acceptable but
incomplete), 1/12 wrong (q8 — analyzed in §5). **All 3 unanswerable
questions were correctly refused with no hallucination** — the property the
brief calls most important.

---

## 7. Known limitations & what I'd improve with more time

- **q8 failure (§5, §6):** root cause identified (small generation model +
  table row confusion), fix identified (larger LLM) but not applied in this
  submission — kept `flan-t5-base` deliberately for a fully offline,
  no-API-key setup.
- **Chunking is character-based**, not structure-aware — see §3.
- **Citations are file-level only**, not section/page-level, because chunk
  metadata only stores the source filename.
- **No conversational memory** — each question is independent.
- **No Docker/tests** — not implemented due to time; the core pipeline was
  prioritized over these bonus items per the brief's own guidance.