# src/generator.py
import os
import requests
import textwrap

def generate_with_hf(prompt: str, hf_api_key: str, model: str="mistralai/Mistral-7B-Instruct-v0.2"):
    # Uses Hugging Face Inference API
    HF_URL = f"https://api-inference.huggingface.co/models/{model}"
    headers = {"Authorization": f"Bearer {hf_api_key}"}
    payload = {"inputs": prompt, "parameters": {"max_new_tokens": 256, "temperature": 0.2}}
    resp = requests.post(HF_URL, headers=headers, json=payload, timeout=60)
    resp.raise_for_status()
    out = resp.json()
    if isinstance(out, list) and "generated_text" in out[0]:
        return out[0]["generated_text"]
    # other shapes
    if isinstance(out, dict) and "generated_text" in out:
        return out["generated_text"]
    # fallback
    return str(out)

def generate_with_openai(prompt: str, openai_api_key: str, model: str = "gpt-4o-mini"):
    try:
        import openai
    except Exception as e:
        raise RuntimeError("openai library not installed or import failed") from e
    openai.api_key = openai_api_key
    resp = openai.ChatCompletion.create(
        model=model,
        messages=[{"role":"user","content":prompt}],
        max_tokens=256,
        temperature=0.2
    )
    return resp.choices[0].message.content

def simple_fallback(prompt: str, chunks):
    # If no API keys, build a short extractive answer by merging chunks
    joined = "\n\n".join([f"Source ({c['source']}):\n{c['text'][:400].strip()}" for c in chunks])
    out = f"Context excerpts:\n{joined}\n\nBased on the above contexts, an answer to your question would be:\n"
    # naive: substitute by giving the context as "answer"
    return textwrap.shorten(out + joined, width=2000, placeholder="...")

def build_prompt(query: str, chunks):
    context = "\n\n".join([f"[{c['source']}]\n{c['text']}" for c in chunks])
    prompt = f"You are a helpful educational assistant. Use the provided context to answer the user's question concisely and cite the sources.\n\nContext:\n{context}\n\nUser question: {query}\n\nAnswer:"
    return prompt

def generate_answer(query: str, chunks, hf_api_key=None, openai_api_key=None, hf_model="google/flan-t5-large", openai_model="gpt-4o-mini"):
    prompt = build_prompt(query, chunks)
    if hf_api_key:
        try:
            return generate_with_hf(prompt, hf_api_key, hf_model)
        except Exception as e:
            return f"[HF error] {e}\n\nFallback answer:\n" + simple_fallback(prompt, chunks)
    if openai_api_key:
        try:
            return generate_with_openai(prompt, openai_api_key, model=openai_model)
        except Exception as e:
            return f"[OpenAI error] {e}\n\nFallback answer:\n" + simple_fallback(prompt, chunks)
    # no keys: fallback
    return simple_fallback(prompt, chunks)
