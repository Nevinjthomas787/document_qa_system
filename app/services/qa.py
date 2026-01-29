from functools import lru_cache
from fastembed import TextEmbedding
from .weaviate_store import COLLECTION
from .llm import llm

@lru_cache(maxsize=1)
def get_embedder():
    return TextEmbedding(model_name="BAAI/bge-small-en-v1.5")

def retrieve(client, query: str, k: int = 5):
    col = client.collections.get(COLLECTION)
    qvec = list(get_embedder().embed([query]))[0]
    res = col.query.near_vector(near_vector=qvec, limit=k)

    out = []
    for obj in res.objects:
        out.append({
            "text": obj.properties.get("text"),
            "source": obj.properties.get("source"),
            "page": obj.properties.get("page"),
        })
    return out

def synthesize(query: str, ctx):

    if not ctx:
        return "I couldn't find relevant information in the ingested documents."

    # 1) send fewer chunks
    ctx = ctx[:3]  # top 3 only

    # 2) trim each chunk to reduce prompt size (big speedup)
    def trim(t: str, n: int = 900) -> str:
        t = t or ""
        return t[:n]

    context = "\n\n".join(
        [f"{c['source']} p{c['page']}:\n{trim(c['text'])}" for c in ctx]
    )

    prompt = f"""
Answer using ONLY the context. Be concise and specific.
If the answer is not in the context, say: Not found in the provided documents.

Question: {query}

Context:
{context}

Output format:
Answer: <2-4 lines>
Summary:
- <bullet 1>
- <bullet 2>
- <bullet 3>
Sources: <file p#>, <file p#>
"""

    return llm(prompt)
