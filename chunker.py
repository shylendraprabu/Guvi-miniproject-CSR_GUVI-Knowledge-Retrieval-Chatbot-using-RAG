# src/chunker.py
from typing import List, Dict
import json
from pathlib import Path

def char_chunk(text: str, chunk_size: int = 800, overlap: int = 200) -> List[str]:
    if len(text) <= chunk_size:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
        if start >= len(text):
            break
    return chunks

def chunk_and_save(docs, out_path: str = "data/processed/chunks.jsonl", chunk_size=800, overlap=200):
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(out_path, "w", encoding="utf-8") as fw:
        for d in docs:
            chunks = char_chunk(d["text"], chunk_size=chunk_size, overlap=overlap)
            for idx, c in enumerate(chunks):
                obj = {
                    "id": f"{d['id']}_chunk_{idx}",
                    "source": d["source"],
                    "text": c
                }
                fw.write(json.dumps(obj, ensure_ascii=False) + "\n")
                count += 1
    return count

if __name__ == "__main__":
    docs = [{"id":"sample.txt","source":"sample.txt","text":"A"*2000}]
    print("chunks created:", chunk_and_save(docs))
