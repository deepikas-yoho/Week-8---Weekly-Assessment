"""Long-term memory: 1-3 facts per run stored as embeddings, retrieved by a later run.

Short-term memory is the sliding window of messages kept in the agent state (see agent.trim_window).
Only facts derived from trusted internal tools (sales DB, calculator) are stored - never raw KB text -
so a poisoned document cannot plant instructions in memory.
"""
import hashlib
import json
import math
import re
import time

from . import config, db

DIM = 256


def _hash_embed(text):
    """Offline fallback embedding (hashed bag of words). Good enough for demos and tests."""
    vec = [0.0] * DIM
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        h = int(hashlib.md5(word.encode()).hexdigest(), 16)
        vec[h % DIM] += 1.0
    return _norm(vec)


def _norm(vec):
    n = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / n for v in vec]


def embed(text):
    if config.OPENAI_API_KEY and config.LLM_MODE != "mock":
        try:
            from openai import OpenAI

            client = OpenAI(api_key=config.OPENAI_API_KEY)
            return client.embeddings.create(model=config.EMBEDDING_MODEL, input=text).data[0].embedding
        except Exception:
            pass   # fall back to the local embedding
    return _hash_embed(text)


def cosine(a, b):
    if len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / ((math.sqrt(sum(x * x for x in a)) or 1) * (math.sqrt(sum(y * y for y in b)) or 1))


def extract_facts(state):
    """Pick 1-3 durable facts from a finished run (trusted tools only)."""
    facts = []
    for s in state["steps"]:
        obs = str(s.get("observation", ""))
        args = s.get("action_input")
        if s["action"] == "query_sales" and obs.isdigit() and isinstance(args, dict):
            facts.append(f"{args['month'].capitalize()} sales were {obs}")
        elif s["action"] == "calculate" and not obs.startswith("ERROR") and isinstance(args, dict):
            facts.append(f"Calculation {args['expression']} gave {obs}")
    return facts[:3]


def store_facts(user_id, run_id, facts):
    for fact in facts:
        db.execute(
            "INSERT INTO memories(user_id, run_id, fact, embedding_json, created_at) VALUES (?,?,?,?,?)",
            (user_id, run_id, fact, json.dumps(embed(fact)), time.time()),
        )


def retrieve(user_id, query, k=3, threshold=0.3):
    q = embed(query)
    scored = []
    for row in db.query("SELECT fact, embedding_json FROM memories WHERE user_id=?", (user_id,)):
        score = cosine(q, json.loads(row["embedding_json"]))
        if score >= threshold:
            scored.append((score, row["fact"]))
    scored.sort(reverse=True)
    seen, out = set(), []
    for _, fact in scored:
        if fact not in seen:
            seen.add(fact)
            out.append(fact)
    return out[:k]
