# src/preprocess.py
import re
import html
import unicodedata

def clean_text(text: str) -> str:
    # basic cleaning
    text = html.unescape(text)
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\[\d+\]", "", text)   # remove inline references like [1]
    return text.strip()

def preprocess_docs(docs):
    """
    docs: list of dicts with keys 'id', 'source', 'text'
    returns list with cleaned text
    """
    out = []
    for d in docs:
        cleaned = clean_text(d.get("text", ""))
        out.append({"id": d.get("id"), "source": d.get("source"), "text": cleaned})
    return out

if __name__ == "__main__":
    sample = [{"id":"a","source":"a.txt","text":"Hello   world\n\n [1]"}]
    print(preprocess_docs(sample))
