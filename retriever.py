# src/retriever.py
from sentence_transformers import SentenceTransformer
from src.vector_store import VectorStore
import json

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_FILE = "data/processed/chunks.jsonl"

class Retriever:
    def __init__(self, embed_model: str = EMBED_MODEL):
        self.model = SentenceTransformer(embed_model)
        self.vs = VectorStore()
        # load chunk file into memory map
        self.id2text = {}
        with open(CHUNK_FILE, "r", encoding="utf-8") as rf:
            for line in rf:
                obj = json.loads(line)
                self.id2text[obj["id"]] = obj["text"]

    def retrieve(self, query: str, k: int = 4):
        q_emb = self.model.encode([query], convert_to_numpy=True)
        hits = self.vs.search(q_emb[0], top_k=k)
        # attach text
        for h in hits:
            h["text"] = self.id2text.get(h["id"], "")
        return hits

if __name__ == "__main__":
    r = Retriever()
    print(r.retrieve("What is Python", k=3))
