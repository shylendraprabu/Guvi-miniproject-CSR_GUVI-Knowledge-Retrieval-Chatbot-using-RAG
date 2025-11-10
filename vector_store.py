# src/vector_store.py
import faiss
import json
from pathlib import Path

INDEX_PATH = "embeddings/index.faiss"
META_PATH = "embeddings/metadata.jsonl"

class VectorStore:
    def __init__(self, index_path: str = INDEX_PATH, meta_path: str = META_PATH):
        if not Path(index_path).exists():
            raise FileNotFoundError(f"Index file not found at {index_path}. Build index first.")
        self.index = faiss.read_index(index_path)
        self.meta = []
        with open(meta_path, "r", encoding="utf-8") as rf:
            for line in rf:
                self.meta.append(json.loads(line))

    def search(self, embedding, top_k=5):
        import numpy as np
        emb = embedding.astype("float32")
        faiss.normalize_L2(emb.reshape(1, -1))
        D, I = self.index.search(emb.reshape(1, -1), top_k)
        results = []
        for score, idx in zip(D[0], I[0]):
            if idx == -1:
                continue
            m = self.meta[idx]
            results.append({"score": float(score), "id": m["id"], "source": m.get("source"), "meta_index": idx})
        return results
