# src/embedder.py
import json
from pathlib import Path
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
INDEX_PATH = "embeddings/index.faiss"
META_PATH = "embeddings/metadata.jsonl"
CHUNK_FILE = "data/processed/chunks.jsonl"

def build_index(chunk_file: str = CHUNK_FILE, index_path: str = INDEX_PATH, meta_path: str = META_PATH):
    Path("embeddings").mkdir(parents=True, exist_ok=True)
    model = SentenceTransformer(EMBED_MODEL)
    texts = []
    metas = []
    with open(chunk_file, "r", encoding="utf-8") as rf:
        for line in rf:
            obj = json.loads(line)
            texts.append(obj["text"])
            metas.append({"id": obj["id"], "source": obj.get("source")})
    if not texts:
        raise ValueError("No chunks found. Run chunker first.")
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    embeddings = embeddings.astype("float32")
    # normalize for cosine similarity with inner product
    faiss.normalize_L2(embeddings)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    faiss.write_index(index, index_path)
    with open(meta_path, "w", encoding="utf-8") as wf:
        for m in metas:
            wf.write(json.dumps(m, ensure_ascii=False) + "\n")
    return {"index_path": index_path, "meta_path": meta_path, "n_vectors": embeddings.shape[0]}

if __name__ == "__main__":
    print(build_index())
