from typing import TypedDict, List, Dict, Any
from langgraph.graph import StateGraph, END
from .qa import retrieve, llm_answer
from .llm import llm

class State(TypedDict):
    query: str
    top_k: int
    subquestions: List[str]
    contexts: List[Dict[str, Any]]
    answer: str

def decompose_node(state: State) -> State:
    prompt = f"""
Break this question into 2-4 atomic sub-questions (no numbering, one per line).
Question: {state['query']}
"""
    text = llm(prompt)
    subs = [s.strip("- ").strip() for s in text.splitlines() if s.strip()]
    if not subs:
        subs = [state["query"]]
    state["subquestions"] = subs
    return state

def retrieve_node(state: State, client) -> State:
    all_ctx = []
    for sq in state["subquestions"]:
        all_ctx.extend(retrieve(client, sq, state["top_k"]))
    # simple dedupe by (source,page,text)
    seen = set()
    dedup = []
    for c in all_ctx:
        key = (c["source"], c["page"], c["text"])
        if key not in seen:
            seen.add(key)
            dedup.append(c)
    state["contexts"] = dedup
    return state

def synthesize_node(state: State) -> State:
    state["answer"] = llm_answer(state["query"], state["contexts"])
    return state

def build_graph():
    g = StateGraph(State)
    g.add_node("decompose", decompose_node)
    g.add_node("synthesize", synthesize_node)
    g.set_entry_point("decompose")
    g.add_edge("decompose", "synthesize")
    g.add_edge("synthesize", END)
    return g.compile()
