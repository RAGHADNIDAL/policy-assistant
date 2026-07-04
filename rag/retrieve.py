import chromadb
from sentence_transformers import SentenceTransformer


model = SentenceTransformer("all-MiniLM-L6-v2")


client = chromadb.PersistentClient(path="./vector_db")
collection = client.get_collection("policies")


#
def retrieve(question, k=3):
    try:
        # 1. Embed question
        q_emb = model.encode(question).tolist()

        
        results = collection.query(
            query_embeddings=[q_emb],
            n_results=k
        )

        
        docs = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]

        
        if not docs:
            return []

        
        retrieved_items = []

        for i, doc in enumerate(docs):
            meta = metadatas[i] if i < len(metadatas) else {}

            source_file = meta.get("source", "Unknown Policy") if meta else "Unknown Policy"

            retrieved_items.append({
                "text": doc,
                "source": source_file
            })

        return retrieved_items

    except Exception:
        
        return []