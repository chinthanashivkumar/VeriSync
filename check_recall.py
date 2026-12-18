import contextlib
import io
import json

import numpy as np

with contextlib.redirect_stdout(io.StringIO()):
    from core.index import get_index, get_embeddings, tokenize
    from core.retriever import search

bm25, clauses = get_index()
emb, model = get_embeddings()
qs = json.load(open("data/eval_questions.json", encoding="utf-8"))


def top_files_bm25(question, k):
    s = bm25.get_scores(tokenize(question))
    order = sorted(range(len(clauses)), key=lambda i: -s[i])
    files = []
    for i in order:
        if s[i] <= 0:
            break
        f = clauses[i]["file"]
        if f not in files:
            files.append(f)
        if len(files) >= k:
            break
    return files


found5 = found20 = total = 0
print("Answerable questions:")
for q in qs:
    if q["type"] != "answerable":
        continue
    total += 1
    files20 = []
    for h in search(q["question"], k=20):
        if h["file"] not in files20:
            files20.append(h["file"])
    in5 = q["file"] in files20[:5]
    in20 = q["file"] in files20
    found5 += in5
    found20 += in20
    cos = float((emb @ model.encode(q["question"], normalize_embeddings=True)).max())
    print(f"Q{q['id']}: top5={in5} top20={in20} best cosine={cos:.3f}")

print("\nUnanswerable questions:")
for q in qs:
    if q["type"] == "unanswerable":
        cos = float((emb @ model.encode(q["question"], normalize_embeddings=True)).max())
        print(f"Q{q['id']}: best cosine={cos:.3f}")

b5 = b_total = 0
for q in qs:
    if q["type"] != "answerable" or q["id"] > 5:
        continue
    b_total += 1
    b5 += q["file"] in top_files_bm25(q["question"], 5)

print(f"\nRecall@5 = {found5}/{total}")
print(f"Recall@20 = {found20}/{total}")
print(f"BM25-only Recall@5 (original 5) = {b5}/{b_total}")