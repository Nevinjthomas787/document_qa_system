from fastapi import FastAPI
from pydantic import BaseModel

from app.services.weaviate_store import get_client, ensure_schema
from app.services.ingest import ingest_folder
from app.services.qa import retrieve, synthesize

app = FastAPI(title="Document QA (FastEmbed + Weaviate)")

class IngestReq(BaseModel):
    folder: str = "/app/data/docs"

class AskReq(BaseModel):
    query: str
    top_k: int = 5

@app.get("/health")
def health():
    return {"status": "up"}

@app.post("/ingest")
def ingest(req: IngestReq):
    client = get_client()
    ensure_schema(client)
    count = ingest_folder(client, req.folder)
    client.close()
    return {"status": "ok", "chunks_ingested": count}

@app.post("/ask")
def ask(req: AskReq):
    client = get_client()
    ensure_schema(client)

    ctx = retrieve(client, req.query, req.top_k)  # list of dicts
    answer = synthesize(req.query, ctx)

    client.close()

    return {
        "answer": answer,
        "contexts": [c["text"] for c in ctx],  # <-- list[str] for Ragas
        "sources": [{"source": c["source"], "page": c["page"]} for c in ctx]
    }
