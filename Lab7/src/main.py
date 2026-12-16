"""
Lab 7: Эмбеддинги и семантический поиск.
Модель: intfloat/multilingual-e5-small (384 dim, с префиксами query:/passage:).
"""

import os
import json
import time
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

try:
    import faiss
    HAS_FAISS = True
except ImportError:
    HAS_FAISS = False

# ---------- Пути ----------
SCRIPT_DIR = Path(__file__).resolve().parent
LAB7_DIR = SCRIPT_DIR.parent
DATA_DIR = LAB7_DIR / "data"
RESULT_DIR = LAB7_DIR / "result"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

CORPUS_PATH = DATA_DIR / "corpus.json"
QUERIES_PATH = DATA_DIR / "queries.json"
CORPUS_DEV_PATH = DATA_DIR / "corpus_dev.json"

RESULTS_PATH = RESULT_DIR / "search_results.json"
METRICS_PATH = RESULT_DIR / "metrics.json"
CHUNK_PATH = RESULT_DIR / "chunk_experiment.json"
FAISS_PATH = RESULT_DIR / "faiss_comparison.json"
INDIV_PATH = RESULT_DIR / "individual.json"
EXAMPLES_MD = RESULT_DIR / "examples.md"

MODEL_NAME = "intfloat/multilingual-e5-small"

# ---------- Модель ----------
def load_model():
    print(f"Загрузка модели: {MODEL_NAME}")
    t0 = time.perf_counter()
    model = SentenceTransformer(MODEL_NAME)
    print(f"  загружена за {time.perf_counter() - t0:.2f} с, размерность: {model.get_sentence_embedding_dimension()}")
    return model


def uses_prefix(model_name: str) -> bool:
    """E5-модели требуют префиксы query:/passage:."""
    return "e5" in model_name.lower()


def encode_passages(model, texts, model_name=MODEL_NAME):
    if uses_prefix(model_name):
        texts = [f"passage: {t}" for t in texts]
    t0 = time.perf_counter()
    emb = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return emb.astype(np.float32), time.perf_counter() - t0


def encode_queries(model, texts, model_name=MODEL_NAME):
    if uses_prefix(model_name):
        texts = [f"query: {t}" for t in texts]
    return model.encode(texts, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)


# ---------- Поиск ----------
def semantic_search(query_emb, doc_emb, documents, k=5):
    scores = doc_emb @ query_emb  # cosine, если нормализовано
    order = np.argsort(-scores)[:k]
    return [{
        "rank": i + 1,
        "doc_id": documents[j]["id"],
        "score": float(scores[j]),
        "text": documents[j]["text"],
        "category": documents[j].get("category", ""),
    } for i, j in enumerate(order)]


def build_tfidf(documents):
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=5000, sublinear_tf=True)
    matrix = vec.fit_transform([d["text"] for d in documents])
    return vec, matrix


def keyword_search(query, vec, matrix, documents, k=5):
    q = vec.transform([query])
    scores = cosine_similarity(q, matrix)[0]
    order = np.argsort(-scores)[:k]
    return [{
        "rank": i + 1,
        "doc_id": documents[j]["id"],
        "score": float(scores[j]),
        "text": documents[j]["text"],
        "category": documents[j].get("category", ""),
    } for i, j in enumerate(order)]


# ---------- Метрики ----------
def compute_metrics(top_ids_per_query, relevant_sets, k=3, latencies=None):
    """top_ids_per_query: dict[query_id -> list[doc_id] в порядке ранга]
       relevant_sets: dict[query_id -> set(relevant)]"""
    prec, rec, rr = [], [], []
    per_query = []
    for qid, top_ids in top_ids_per_query.items():
        rel = relevant_sets[qid]
        top_k = top_ids[:k]
        rel_in_k = sum(1 for x in top_k if x in rel)
        p = rel_in_k / k
        r = rel_in_k / len(rel) if rel else 0.0
        first_rank = None
        for i, x in enumerate(top_ids, 1):
            if x in rel:
                first_rank = i
                break
        rr_q = 1.0 / first_rank if first_rank else 0.0
        prec.append(p)
        rec.append(r)
        rr.append(rr_q)
        per_query.append({
            "query_id": qid,
            "precision@3": round(p, 4),
            "recall@3": round(r, 4),
            "first_relevant_rank": first_rank,
            "rr": round(rr_q, 4),
        })
    out = {
        "precision@3": round(float(np.mean(prec)), 4) if prec else 0.0,
        "recall@3": round(float(np.mean(rec)), 4) if rec else 0.0,
        "mrr": round(float(np.mean(rr)), 4) if rr else 0.0,
        "per_query": per_query,
    }
    if latencies:
        out["mean_latency_ms"] = round(float(np.mean(latencies)) * 1000, 2)
    return out


# ---------- Эксперимент с фрагментами ----------
def chunk_text(text, chunk_size, overlap):
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return chunks


def run_chunk_experiment(long_docs, queries, model):
    """long_docs: список документов; queries: list of dict {id, query, relevant}"""
    results = {}
    for scheme_name, chunk_size, overlap in [("A_400", 400, 80), ("B_1000", 1000, 200)]:
        print(f"  Схема {scheme_name} (size={chunk_size}, overlap={overlap}):")
        chunks = []
        for doc in long_docs:
            for i, piece in enumerate(chunk_text(doc["text"], chunk_size, overlap)):
                chunks.append({
                    "id": f"{doc['id']}_c{i}",
                    "doc_id": doc["id"],
                    "text": piece,
                })
        print(f"    фрагментов: {len(chunks)}")
        emb, _ = encode_passages(model, [c["text"] for c in chunks])

        # для запроса релевантны все фрагменты исходного документа
        top_ids_per_query = {}
        latencies = []
        search_top = {}
        for q in queries:
            q_emb = encode_queries(model, [q["query"]])[0]
            t0 = time.perf_counter()
            res = semantic_search(q_emb, emb, chunks, k=5)
            latencies.append(time.perf_counter() - t0)
            top_ids_per_query[q["id"]] = [r["doc_id"] for r in res]
            search_top[q["id"]] = [{"rank": r["rank"], "doc_id": r["doc_id"], "score": r["score"]} for r in res]

        # эталон — множество doc_id из relevant
        relevant_sets = {q["id"]: set(q["relevant"]) for q in queries}
        metrics = compute_metrics(top_ids_per_query, relevant_sets, k=3, latencies=latencies)
        results[scheme_name] = {
            "chunk_size": chunk_size,
            "overlap": overlap,
            "n_chunks": len(chunks),
            "metrics": metrics,
            "search_top": search_top,
        }
        print(f"    P@3={metrics['precision@3']}, R@3={metrics['recall@3']}, MRR={metrics['mrr']}")
    return results


# ---------- FAISS ----------
def faiss_search_experiment(doc_emb, query_emb, documents, k=5):
    if not HAS_FAISS:
        return {"available": False, "reason": "faiss-cpu не установлен"}
    dim = doc_emb.shape[1]
    index = faiss.IndexFlatIP(dim)  # inner product = cosine для нормализованных
    index.add(doc_emb)

    t0 = time.perf_counter()
    scores, idx = index.search(query_emb.reshape(1, -1), k)
    elapsed_faiss = time.perf_counter() - t0

    t0 = time.perf_counter()
    scores_np = doc_emb @ query_emb
    order_np = np.argsort(-scores_np)[:k]
    elapsed_np = time.perf_counter() - t0

    return {
        "available": True,
        "faiss_ms": round(elapsed_faiss * 1000, 3),
        "numpy_ms": round(elapsed_np * 1000, 3),
        "faiss_top_ids": [documents[int(i)]["id"] for i in idx[0]],
        "numpy_top_ids": [documents[int(j)]["id"] for j in order_np],
        "same_order": list(idx[0]) == list(order_np),
    }


# ---------- Основной прогон ----------
def run_main_experiment(model):
    print("\n=== Основной эксперимент ===")
    corpus = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))["documents"]
    queries = json.loads(QUERIES_PATH.read_text(encoding="utf-8"))["queries"]

    texts = [d["text"] for d in corpus]
    print(f"  Документов: {len(corpus)}")

    doc_emb, encode_time = encode_passages(model, texts)
    print(f"  Кодирование корпуса: {encode_time:.2f} с, shape: {doc_emb.shape}")

    # TF-IDF
    tfidf_vec, tfidf_matrix = build_tfidf(corpus)

    # Поиск
    sem_top, kw_top = {}, {}
    sem_lat, kw_lat = [], []
    query_embs = encode_queries(model, [q["query"] for q in queries])

    for i, q in enumerate(queries):
        q_emb = query_embs[i]
        t0 = time.perf_counter()
        sem = semantic_search(q_emb, doc_emb, corpus, k=5)
        sem_lat.append(time.perf_counter() - t0)
        sem_top[q["id"]] = sem

        t0 = time.perf_counter()
        kw = keyword_search(q["query"], tfidf_vec, tfidf_matrix, corpus, k=5)
        kw_lat.append(time.perf_counter() - t0)
        kw_top[q["id"]] = kw

    # Метрики
    relevant_sets = {q["id"]: set(q["relevant"]) for q in queries}
    sem_metrics = compute_metrics(
        {qid: [r["doc_id"] for r in sem_top[qid]] for qid in sem_top},
        relevant_sets, k=3, latencies=sem_lat
    )
    kw_metrics = compute_metrics(
        {qid: [r["doc_id"] for r in kw_top[qid]] for qid in kw_top},
        relevant_sets, k=3, latencies=kw_lat
    )

    print(f"  Ключевой поиск:  P@3={kw_metrics['precision@3']}  R@3={kw_metrics['recall@3']}  MRR={kw_metrics['mrr']}  latency={kw_metrics['mean_latency_ms']} ms")
    print(f"  Семантический:   P@3={sem_metrics['precision@3']}  R@3={sem_metrics['recall@3']}  MRR={sem_metrics['mrr']}  latency={sem_metrics['mean_latency_ms']} ms")

    # FAISS
    print("\n=== FAISS ===")
    faiss_res = []
    for i, q in enumerate(queries[:5]):  # первые 5 запросов для FAISS
        res = faiss_search_experiment(doc_emb, query_embs[i], corpus, k=5)
        res["query_id"] = q["id"]
        faiss_res.append(res)
    print(f"  FAISS: {'OK' if faiss_res[0].get('available') else faiss_res[0].get('reason')}")
    if faiss_res[0].get("available"):
        print(f"  FAISS vs NumPy: same_order={faiss_res[0]['same_order']}, "
              f"FAISS={faiss_res[0]['faiss_ms']} ms, NumPy={faiss_res[0]['numpy_ms']} ms")

    return {
        "model": MODEL_NAME,
        "embedding_dim": int(doc_emb.shape[1]),
        "n_documents": len(corpus),
        "encode_time_s": round(encode_time, 3),
        "semantic_metrics": sem_metrics,
        "keyword_metrics": kw_metrics,
        "semantic_top": sem_top,
        "keyword_top": kw_top,
        "faiss": faiss_res,
    }


# ---------- Индивидуальное задание ----------
def run_individual(model):
    print("\n=== Индивидуальное задание (безопасная разработка) ===")
    corpus = json.loads(CORPUS_DEV_PATH.read_text(encoding="utf-8"))["documents"]
    queries = json.loads(CORPUS_DEV_PATH.read_text(encoding="utf-8"))["queries"]

    texts = [d["text"] for d in corpus]
    doc_emb, encode_time = encode_passages(model, texts)
    query_embs = encode_queries(model, [q["query"] for q in queries])

    sem_top = {}
    lat = []
    for i, q in enumerate(queries):
        t0 = time.perf_counter()
        sem_top[q["id"]] = semantic_search(query_embs[i], doc_emb, corpus, k=5)
        lat.append(time.perf_counter() - t0)

    relevant_sets = {q["id"]: set(q["relevant"]) for q in queries}
    sem_metrics = compute_metrics(
        {qid: [r["doc_id"] for r in sem_top[qid]] for qid in sem_top},
        relevant_sets, k=3, latencies=lat
    )
    print(f"  Семантический: P@3={sem_metrics['precision@3']}  R@3={sem_metrics['recall@3']}  MRR={sem_metrics['mrr']}")
    return {
        "corpus_size": len(corpus),
        "queries_n": len(queries),
        "encode_time_s": round(encode_time, 3),
        "semantic_metrics": sem_metrics,
        "semantic_top": sem_top,
    }


# ---------- Эксперимент с фрагментами (на длинных документах) ----------
def run_chunking_experiment(model):
    """Возьмём 5 «длинных» документов (склеим по 2-3 из корпуса) и разобьём."""
    corpus = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))["documents"]
    # склеим соседние документы в длинные тексты (3000+ символов)
    groups = [
        ("long_01", " ".join(d["text"] for d in corpus[0:5])),
        ("long_02", " ".join(d["text"] for d in corpus[5:10])),
        ("long_03", " ".join(d["text"] for d in corpus[10:15])),
        ("long_04", " ".join(d["text"] for d in corpus[15:20])),
        ("long_05", " ".join(d["text"] for d in corpus[20:25])),
    ]
    long_docs = [{"id": gid, "text": text} for gid, text in groups]

    # Используем те же 10 запросов, эталоны — по группам
    query_to_group = {
        "q01": "long_01", "q02": "long_02", "q03": "long_03",
        "q04": "long_04", "q05": "long_05",
    }
    queries = json.loads(QUERIES_PATH.read_text(encoding="utf-8"))["queries"]
    sub_queries = [q for q in queries if q["id"] in query_to_group]
    for q in sub_queries:
        q["relevant"] = [query_to_group[q["id"]]]

    print("\n=== Эксперимент с размером фрагмента ===")
    print(f"  Длинных документов: {len(long_docs)}, средняя длина: {np.mean([len(d['text']) for d in long_docs]):.0f} символов")
    return run_chunk_experiment(long_docs, sub_queries, model)


# ---------- Сохранение ----------
def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)
    print(f"  {path.name}")


def save_examples(main_res):
    lines = ["# Примеры результатов\n", f"\nМодель: `{main_res['model']}`, размерность: {main_res['embedding_dim']}\n"]
    # Топ-3 для 5 запросов — семантический vs ключевой
    queries_sample = json.loads(QUERIES_PATH.read_text(encoding="utf-8"))["queries"][:5]
    for q in queries_sample:
        qid = q["id"]
        lines.append(f"\n## {qid}: {q['query']}\n")
        lines.append(f"\n**Релевантные (эталон):** {', '.join(q['relevant'])}\n")
        lines.append("\n### Семантический поиск\n")
        lines.append("| Rank | Doc | Score | Category | Text |\n|---:|---|---:|---|---|\n")
        for r in main_res["semantic_top"][qid][:3]:
            lines.append(f"| {r['rank']} | {r['doc_id']} | {r['score']:.3f} | {r['category']} | {r['text'][:100]}... |\n")
        lines.append("\n### Ключевой поиск (TF-IDF)\n")
        lines.append("| Rank | Doc | Score | Category | Text |\n|---:|---|---:|---|---|\n")
        for r in main_res["keyword_top"][qid][:3]:
            lines.append(f"| {r['rank']} | {r['doc_id']} | {r['score']:.3f} | {r['category']} | {r['text'][:100]}... |\n")
    EXAMPLES_MD.write_text("".join(lines), encoding="utf-8")
    print(f"  {EXAMPLES_MD.name}")


# ---------- Main ----------
if __name__ == "__main__":
    print("=" * 60)
    print("Lab 7: Embeddings & Semantic Search")
    print("=" * 60)

    model = load_model()

    # 1. Основной эксперимент
    main_res = run_main_experiment(model)
    save_json(main_res, RESULTS_PATH)
    save_json({
        "semantic": main_res["semantic_metrics"],
        "keyword": main_res["keyword_metrics"],
        "model": main_res["model"],
        "embedding_dim": main_res["embedding_dim"],
        "n_documents": main_res["n_documents"],
        "encode_time_s": main_res["encode_time_s"],
    }, METRICS_PATH)
    save_examples(main_res)

    # 2. Индивидуальное задание
    indiv_res = run_individual(model)
    save_json(indiv_res, INDIV_PATH)

    # 3. Фрагменты
    chunk_res = run_chunking_experiment(model)
    save_json(chunk_res, CHUNK_PATH)

    # 4. FAISS
    save_json(main_res["faiss"], FAISS_PATH)

    print("\n=== Готово ===")
    print(f"  {RESULTS_PATH}")
    print(f"  {METRICS_PATH}")
    print(f"  {CHUNK_PATH}")
    print(f"  {FAISS_PATH}")
    print(f"  {INDIV_PATH}")
    print(f"  {EXAMPLES_MD}")