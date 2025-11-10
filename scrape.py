from pathlib import Path
from typing import List, Dict

def load_text_files(folder: str = "data/raw") -> List[Dict]:
    p = Path(folder)
    docs = []
    for f in p.glob("*.txt"):
        text = f.read_text(encoding="utf-8")
        docs.append({
            "id": str(f.name),
            "source": str(f.name),
            "text": text
        })
    return docs

if __name__ == "__main__":
    docs = load_text_files()
    print(f"Loaded {len(docs)} files.")
    for d in docs:
        print("-", d["source"])
