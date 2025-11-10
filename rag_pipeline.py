# src/rag_pipeline.py
from src.retriever import Retriever
from src.generator import generate_answer

class RAGPipeline:
    def __init__(self, hf_api_key: str = None, openai_api_key: str = None):
        self.retriever = Retriever()
        self.hf_api_key = hf_api_key
        self.openai_api_key = openai_api_key

    def answer(self, query: str, k: int = 4):
        hits = self.retriever.retrieve(query, k=k)
        # pass top-k chunk dicts directly
        answer = generate_answer(query, hits, hf_api_key=self.hf_api_key, openai_api_key=self.openai_api_key)
        return {"answer": answer, "retrieved": hits}
