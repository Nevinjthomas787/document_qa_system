import os
import requests

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://host.docker.internal:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "llama3:latest")

def llm(prompt: str) -> str:
    try:
        r = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={
                "model": LLM_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.2,
                    "num_predict": 180
                },
            },
            timeout=120,
        )
        r.raise_for_status()
        return (r.json().get("response") or "").strip()
    except Exception as e:
        # IMPORTANT: don't crash the server if Ollama fails
        return f"LLM error (Ollama): {e}"
