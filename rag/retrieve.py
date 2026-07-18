import chromadb
from sentence_transformers import SentenceTransformer


model = SentenceTransformer("all-MiniLM-L6-v2")


client = chromadb.PersistentClient(path="./vector_db")
collection = client.get_collection("policies")
DISTANCE_THRESHOLD = 1.0


def retrieve(question, k=3):
    try:
        
        q_emb = model.encode(question).tolist()

        
        results = collection.query(
            query_embeddings=[q_emb],
            n_results=k,
            include=["documents", "metadatas", "distances"]
        )

        
        docs = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]
        print("Question:", question)
        print("Distances:", distances)

        
        if not docs:
            return []

        
        retrieved_items = []
        
        for i, doc in enumerate(docs):
          if distances[i] < DISTANCE_THRESHOLD:
            meta = metadatas[i] if i < len(metadatas) else {}

            source_file = meta.get("source", "Unknown Policy") if meta else "Unknown Policy"

            retrieved_items.append({
                "text": doc,
                "source": source_file
            })

        if not retrieved_items:
            return []
        
        return retrieved_items

    except Exception:
        
        return []