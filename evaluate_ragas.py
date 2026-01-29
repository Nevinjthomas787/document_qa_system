import pandas as pd
import requests
from datasets import Dataset

from ragas import evaluate
from ragas.run_config import RunConfig
from ragas.metrics import context_precision, context_recall, faithfulness

from langchain_ollama import ChatOllama


API_URL = "http://localhost:8000/ask"

def ask_api(question: str, top_k: int = 3):
    r = requests.post(API_URL, json={"query": question, "top_k": top_k}, timeout=180)
    r.raise_for_status()
    return r.json()

def main():
    df = pd.read_csv("eval_data.csv")

    rows = []
    for _, row in df.iterrows():
        q = str(row["question"]).strip()
        gt = str(row["ground_truth"]).strip()

        resp = ask_api(q, top_k=3)
        answer = resp.get("answer", "") or ""

        contexts_raw = resp.get("contexts", []) or []
        if contexts_raw and isinstance(contexts_raw[0], dict):
            contexts = [str(c.get("text", "") or "") for c in contexts_raw]
        else:
            contexts = [str(x) for x in contexts_raw]

        # ragas 0.4.3 expects: question, answer, contexts, ground_truth
        rows.append({
            "question": q,
            "answer": answer,
            "contexts": contexts,
            "ground_truth": gt
        })

    dataset = Dataset.from_list(rows)

    # Force JSON-only replies to avoid ragas parser failures
    llm = ChatOllama(
        model="llama3",
        base_url="http://localhost:11434",
        temperature=0,
        num_predict=256,
        system="You are a JSON API. Return ONLY valid minified JSON. No extra words."
    )

    run_config = RunConfig(
        timeout=300,
        max_retries=0,
        max_workers=1
    )

    result = evaluate(
        dataset=dataset,
        metrics=[context_precision, context_recall, faithfulness],
        llm=llm,
        run_config=run_config,
        raise_exceptions=False
    )

    print("\n===== RAGAS SCORES =====")
    print(result)

    print("\n===== PER-QUESTION TABLE =====")
    print(result.to_pandas()[["user_input","context_precision","context_recall","faithfulness"]].to_string(index=False))

if __name__ == "__main__":
    main()
