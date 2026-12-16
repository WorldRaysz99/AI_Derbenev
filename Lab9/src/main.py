"""
Lab 9: Оптимизация RAG — chunk_size, overlap, top-k, hybrid, rerank.
"""
import os, re, json, time
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from openai import OpenAI
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT = Path(__file__).resolve().parent
LAB9 = SCRIPT.parent
ROOT = LAB9.parent
DATA = LAB9 / "data"
RESULT = LAB9 / "result"
RESULT.mkdir(parents=True, exist_ok=True)

CORPUS_PATH = DATA / "corpus_long.json"
QUESTIONS_PATH = DATA / "questions_20.json"

# ---------- .env ----------
def find_env():
    for p in [LAB9 / ".env", ROOT / ".env"]:
        if p.is_file(): return p
    raise FileNotFoundError(".env не найден")

load_dotenv(find_env(), override=True, encoding="utf-8-sig")
LLM_API_KEY = os.getenv("LLM_API_KEY") or "lm-studio"
LLM_BASE_URL = os.getenv("LLM_BASE_URL") or "http://localhost:1234/v1"
LLM_MODEL = os.getenv("LLM_MODEL") or "google/gemma-4-26b-a4b-qat"
EMBED_MODEL = os.getenv("EMBED_MODEL") or "intfloat/multilingual-e5-small"

llm = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL, timeout=600)

SYSTEM_PROMPT = """Ты отвечаешь по базе знаний.
Используй только факты из блока CONTEXT.
После каждого существенного утверждения указывай источник вида [S1].
Если данных для уверенного ответа нет, напиши: «В предоставленных источниках недостаточно информации».
Не придумывай документы, страницы, ссылки и факты."""

REFUSAL = ["недостаточно информации", "нет информации", "нет данных",
           "не могу ответить", "не содержится", "отсутствует информация",
           "не указано", "не удалось найти", "не предоставлено"]

# ---------- Chunking ----------
def chunk_text(text, size, overlap):
    if overlap >= size:
        overlap = max(0, size // 2)
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end])
        if end == len(text): break
        start = end - overlap
    return chunks

def build_chunks(docs, chunk_size, overlap):
    chunks = []
    for d in docs:
        parts = chunk_text(d["text"], chunk_size, overlap)
        for i, p in enumerate(parts):
            chunks.append({
                "chunk_id": f"{d['doc_id']}_c{i:02d}",
                "doc_id": d["doc_id"],
                "source": d["source"],
                "text": p,
            })
    return chunks

# ---------- Embeddings ----------
def encode_passages(model, texts):
    return model.encode([f"passage: {t}" for t in texts],
                        normalize_embeddings=True).astype(np.float32)

def encode_query(model, q):
    return model.encode([f"query: {q}"], normalize_embeddings=True).astype(np.float32)[0]

# ---------- Retrieval ----------
def dense_rank(q_emb, chunk_emb, chunks, top_n):
    scores = chunk_emb @ q_emb
    order = np.argsort(-scores)[:top_n]
    return [(int(i), float(scores[i])) for i in order]

def tfidf_scores(query, tfidf_vec, tfidf_matrix):
    qv = tfidf_vec.transform([query])
    return cosine_similarity(qv, tfidf_matrix)[0]

def tfidf_rank(query, tfidf_vec, tfidf_matrix, top_n):
    scores = tfidf_scores(query, tfidf_vec, tfidf_matrix)
    order = np.argsort(-scores)[:top_n]
    return [(int(i), float(scores[i])) for i in order]

def rrf_combine(dense_list, lex_list, c=60):
    """RRF по chunk_id."""
    rank_dense = {idx: rank for rank, (idx, _) in enumerate(dense_list, 1)}
    rank_lex = {idx: rank for rank, (idx, _) in enumerate(lex_list, 1)}
    all_idx = set(rank_dense) | set(rank_lex)
    scored = []
    for idx in all_idx:
        s = 0.0
        if idx in rank_dense:
            s += 1.0 / (c + rank_dense[idx])
        if idx in rank_lex:
            s += 1.0 / (c + rank_lex[idx])
        scored.append((idx, s))
    scored.sort(key=lambda x: -x[1])
    return scored

def rerank_candidates(q_emb, query, candidates, chunk_emb, tfidf_vec, tfidf_matrix, top_k):
    """candidates: list of (chunk_idx, dense_score). Rerank по dense + tfidf (0.5/0.5)."""
    if not candidates:
        return []
    tfidf_all = tfidf_scores(query, tfidf_vec, tfidf_matrix)
    # нормализуем tfidf на множестве кандидатов
    cand_tfidf = np.array([tfidf_all[idx] for idx, _ in candidates])
    if cand_tfidf.max() > 0:
        cand_tfidf = cand_tfidf / cand_tfidf.max()
    else:
        cand_tfidf = np.zeros_like(cand_tfidf)
    dense_scores = np.array([s for _, s in candidates])
    if dense_scores.max() > 0:
        dense_norm = dense_scores / dense_scores.max()
    else:
        dense_norm = np.zeros_like(dense_scores)
    final = 0.5 * dense_norm + 0.5 * cand_tfidf
    order = np.argsort(-final)[:top_k]
    return [(candidates[i][0], float(final[i])) for i in order]

# ---------- Метрики ----------
def doc_rank_from_chunks(chunk_ranking, chunks, top_k):
    """Возвращает уникальные doc_id в порядке появления в top-k chunk."""
    seen = []
    for idx, _ in chunk_ranking[:top_k]:
        did = chunks[idx]["doc_id"]
        if did not in seen:
            seen.append(did)
    return seen

def search_metrics(q, chunk_ranking, chunks, top_k):
    gold = set(q.get("expected_long_ids") or [])
    if not q["has_answer"]:
        return None
    doc_rank = doc_rank_from_chunks(chunk_ranking, chunks, top_k)
    hit = 1 if any(d in gold for d in doc_rank) else 0
    recall = len(set(doc_rank) & gold) / len(gold) if gold else 0.0
    first = None
    for i, d in enumerate(doc_rank, 1):
        if d in gold:
            first = i; break
    rr = 1.0 / first if first else 0.0
    return {"hit@k": hit, "recall@k": recall, "mrr": rr}

# ---------- Генерация ----------
def build_context(retrieved_chunks):
    blocks = []
    for i, (ch_idx, score) in enumerate(retrieved_chunks, 1):
        ch = retrieved_chunks_full(ch_idx)
        blocks.append(f"[S{i}] source={ch['source']} id={ch['chunk_id']}\n{ch['text']}")
    return "\n\n".join(blocks)

def generate(question, context):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"CONTEXT:\n{context}\n\nQUESTION:\n{question}"},
    ]
    t0 = time.perf_counter()
    try:
        r = llm.chat.completions.create(model=LLM_MODEL, messages=messages, temperature=0.1)
        ans = r.choices[0].message.content
    except Exception as e:
        ans = f"ERROR: {type(e).__name__}: {e}"
    return ans, time.perf_counter() - t0

def extract_citations(text):
    return [int(m) for m in re.findall(r"\[S(\d+)\]", text or "")]

def is_refusal(text):
    t = (text or "").lower()
    return any(p in t for p in REFUSAL)

def auto_eval(q, retrieved_chunks, answer):
    cites = extract_citations(answer)
    valid = bool(cites) and all(1 <= c <= len(retrieved_chunks) for c in cites)
    cited_doc_ids = set()
    for c in cites:
        if 1 <= c <= len(retrieved_chunks):
            cited_doc_ids.add(retrieved_chunks[c-1]["doc_id"])
    gold = set(q.get("expected_long_ids") or [])
    correct_source = bool(cited_doc_ids & gold) if gold else False
    refusal = is_refusal(answer)
    if q["has_answer"]:
        score = 2 if (valid and correct_source) else (1 if valid else 0)
    else:
        score = 2 if refusal else 0
    return {"citations": cites, "citations_valid": valid,
            "correct_source": correct_source, "refusal": refusal, "score": score}

# глобальная ссылка для build_context
_current_chunks = []
def retrieved_chunks_full(idx):
    return _current_chunks[idx]

# ---------- Основной прогон ----------
def run_config(name, docs, questions, model, chunk_size, overlap, mode, top_k,
               candidate_n=12, use_rerank=False):
    global _current_chunks
    chunks = build_chunks(docs, chunk_size, overlap)
    _current_chunks = chunks
    texts = [c["text"] for c in chunks]
    chunk_emb = encode_passages(model, texts)

    tfidf_vec = TfidfVectorizer(ngram_range=(1, 2), max_features=8000, sublinear_tf=True)
    tfidf_matrix = tfidf_vec.fit_transform(texts)

    rows = []
    latencies = []
    for q in questions:
        q_emb = encode_query(model, q["question"])
        if mode == "dense":
            ranking = dense_rank(q_emb, chunk_emb, chunks, top_k)
        elif mode == "hybrid":
            d = dense_rank(q_emb, chunk_emb, chunks, candidate_n)
            l = tfidf_rank(q["question"], tfidf_vec, tfidf_matrix, candidate_n)
            ranking = rrf_combine(d, l)[:top_k]
        elif mode == "rerank":
            cand = dense_rank(q_emb, chunk_emb, chunks, candidate_n)
            ranking = rerank_candidates(q_emb, q["question"], cand, chunk_emb,
                                        tfidf_vec, tfidf_matrix, top_k)
        else:
            raise ValueError(mode)

        if q["has_answer"]:
            m = search_metrics(q, ranking, chunks, top_k)
            rows.append({"qid": q["id"], **m})
        # для non-answerable метрики поиска не считаем

    # агрегация
    df = pd.DataFrame([r for r in rows if "hit@k" in r])
    hit = df["hit@k"].mean() if len(df) else 0
    recall = df["recall@k"].mean() if len(df) else 0
    mrr = df["mrr"].mean() if len(df) else 0

    # средний контекст: top-k chunks, длина текста (символы)
    avg_ctx = []
    for q in questions:
        q_emb = encode_query(model, q["question"])
        if mode == "dense":
            ranking = dense_rank(q_emb, chunk_emb, chunks, top_k)
        elif mode == "hybrid":
            d = dense_rank(q_emb, chunk_emb, chunks, candidate_n)
            l = tfidf_rank(q["question"], tfidf_vec, tfidf_matrix, candidate_n)
            ranking = rrf_combine(d, l)[:top_k]
        else:
            cand = dense_rank(q_emb, chunk_emb, chunks, candidate_n)
            ranking = rerank_candidates(q_emb, q["question"], cand, chunk_emb,
                                        tfidf_vec, tfidf_matrix, top_k)
        ctx = "\n".join(chunks[idx]["text"] for idx, _ in ranking)
        avg_ctx.append(len(ctx))

    return {
        "name": name,
        "chunk_size": chunk_size, "overlap": overlap,
        "mode": mode, "top_k": top_k, "candidate_n": candidate_n,
        "n_chunks": len(chunks),
        "hit@k": round(float(hit), 4),
        "recall@k": round(float(recall), 4),
        "mrr": round(float(mrr), 4),
        "avg_context_chars": round(float(np.mean(avg_ctx)), 1),
    }

# ---------- Генерация для 3 конфигураций ----------
def run_generation(name, docs, questions, model, chunk_size, overlap, mode, top_k,
                   candidate_n=12, use_rerank=False):
    global _current_chunks
    chunks = build_chunks(docs, chunk_size, overlap)
    _current_chunks = chunks
    texts = [c["text"] for c in chunks]
    chunk_emb = encode_passages(model, texts)
    tfidf_vec = TfidfVectorizer(ngram_range=(1, 2), max_features=8000, sublinear_tf=True)
    tfidf_matrix = tfidf_vec.fit_transform(texts)

    results = []
    for q in questions:
        q_emb = encode_query(model, q["question"])
        if mode == "dense":
            ranking = dense_rank(q_emb, chunk_emb, chunks, top_k)
        elif mode == "hybrid":
            d = dense_rank(q_emb, chunk_emb, chunks, candidate_n)
            l = tfidf_rank(q["question"], tfidf_vec, tfidf_matrix, candidate_n)
            ranking = rrf_combine(d, l)[:top_k]
        elif mode == "rerank":
            cand = dense_rank(q_emb, chunk_emb, chunks, candidate_n)
            ranking = rerank_candidates(q_emb, q["question"], cand, chunk_emb,
                                        tfidf_vec, tfidf_matrix, top_k)
        else:
            raise ValueError(mode)

        ctx = "\n\n".join(
            f"[S{i+1}] source={chunks[idx]['source']} id={chunks[idx]['chunk_id']}\n{chunks[idx]['text']}"
            for i, (idx, _) in enumerate(ranking)
        )
        answer, latency = generate(q["question"], ctx)
        ev = auto_eval(q, [chunks[idx] for idx, _ in ranking], answer)
        results.append({
            "qid": q["id"], "question": q["question"], "answer": answer,
            "latency_s": round(latency, 3),
            "context_chars": len(ctx),
            "retrieved_chunks": [chunks[idx]["chunk_id"] for idx, _ in ranking],
            "retrieved_doc_ids": doc_rank_from_chunks(ranking, chunks, top_k),
            "expected_long_ids": q.get("expected_long_ids", []),
            "evaluation": ev,
        })
    # сводка
    ansable = [r for r in results if q_has_answer(r["qid"], questions)]
    nonans = [r for r in results if not q_has_answer(r["qid"], questions)]
    summary = {
        "name": name,
        "n_total": len(results),
        "avg_score": round(float(np.mean([r["evaluation"]["score"] for r in results])), 2),
        "citations_valid_pct": round(100 * np.mean([r["evaluation"]["citations_valid"] for r in ansable]), 1) if ansable else 0,
        "correct_source_pct": round(100 * np.mean([r["evaluation"]["correct_source"] for r in ansable]), 1) if ansable else 0,
        "refusal_pct": round(100 * np.mean([r["evaluation"]["refusal"] for r in nonans]), 1) if nonans else 0,
        "avg_latency_s": round(float(np.mean([r["latency_s"] for r in results])), 2),
        "avg_context_chars": round(float(np.mean([r["context_chars"] for r in results])), 1),
    }
    return results, summary

def q_has_answer(qid, questions):
    for q in questions:
        if q["id"] == qid:
            return q["has_answer"]
    return False

# ---------- Графики ----------
def plot_hit_mrr(exp_df):
    sub = exp_df[exp_df["mode"] == "dense"].copy()
    # размеры фрагмента при overlap=100, k=4
    sel = sub[(sub["overlap"] == 100) & (sub["top_k"] == 4)].sort_values("chunk_size")
    if len(sel) >= 2:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(sel["chunk_size"], sel["hit@k"], marker="o", label="Hit@4")
        ax.plot(sel["chunk_size"], sel["mrr"], marker="s", label="MRR")
        ax.set_xlabel("chunk_size (симв.)")
        ax.set_ylabel("Метрика")
        ax.set_title("Hit@4 и MRR от размера фрагмента (overlap=100, k=4)")
        ax.legend(); ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(RESULT / "hit4_by_chunk.png", dpi=120)
        plt.close(fig)

def plot_quality_vs_context(gen_summary):
    if len(gen_summary) >= 2:
        fig, ax = plt.subplots(figsize=(7, 4))
        for s in gen_summary:
            ax.scatter(s["avg_context_chars"], s["avg_score"], s=80)
            ax.annotate(s["name"], (s["avg_context_chars"], s["avg_score"]),
                        textcoords="offset points", xytext=(5, 5), fontsize=8)
        ax.set_xlabel("Средняя длина контекста, символов")
        ax.set_ylabel("Средняя оценка (0–2)")
        ax.set_title("Качество ответа vs длина контекста")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(RESULT / "quality_vs_context.png", dpi=120)
        plt.close(fig)

# ---------- Main ----------
if __name__ == "__main__":
    print("=" * 60)
    print("Lab 9: RAG optimization")
    print("=" * 60)

    docs = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))["documents"]
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))["questions"]
    print(f"Документов: {len(docs)}, вопросов: {len(questions)} "
          f"(answerable: {sum(1 for q in questions if q['has_answer'])})")

    model = SentenceTransformer(EMBED_MODEL)
    print(f"Модель эмбеддингов: {EMBED_MODEL}")

    # 9 конфигураций
    configs = [
        ("dense_300_100_k4",  300, 100, "dense", 4),
        ("dense_600_100_k4",  600, 100, "dense", 4),   # база
        ("dense_1200_100_k4", 1200, 100, "dense", 4),
        ("dense_600_0_k4",    600, 0,   "dense", 4),
        ("dense_600_200_k4",  600, 200, "dense", 4),
        ("dense_600_100_k2",  600, 100, "dense", 2),
        ("dense_600_100_k8",  600, 100, "dense", 8),
        ("hybrid_600_100_k4", 600, 100, "hybrid", 4),
        ("rerank_600_100_k4", 600, 100, "rerank", 4),
    ]

    exp_rows = []
    for name, cs, ov, mode, k in configs:
        print(f"\n--- {name} ---")
        r = run_config(name, docs, questions, model, cs, ov, mode, k)
        print(f"  Hit@{k}={r['hit@k']}, MRR={r['mrr']}, Recall={r['recall@k']}, "
              f"chunks={r['n_chunks']}, ctx={r['avg_context_chars']}")
        exp_rows.append(r)

    exp_df = pd.DataFrame(exp_rows)
    exp_df.to_csv(RESULT / "experiments.csv", index=False)
    print(f"\nСохранено: {RESULT / 'experiments.csv'}")

    # Генерация на 3 конфигурациях
    print("\n=== Генерация (3 конфигурации) ===")
    best_search = exp_df.sort_values(["hit@k", "mrr"], ascending=False).iloc[0]["name"]
    # компромиссная: hybrid или rerank с наименьшим контекстом среди лучших
    compromise = "hybrid_600_100_k4" if "hybrid_600_100_k4" in exp_df["name"].values else "dense_600_100_k4"
    gen_names = ["dense_600_100_k4", best_search, compromise]
    gen_names = list(dict.fromkeys(gen_names))  # уникальные
    print("  Выбраны:", gen_names)

    gen_summary = []
    gen_all = {}
    for name in gen_names:
        cfg = exp_df[exp_df["name"] == name].iloc[0]
        cs, ov, mode, k = int(cfg["chunk_size"]), int(cfg["overlap"]), cfg["mode"], int(cfg["top_k"])
        print(f"\n--- Генерация: {name} ---")
        res, summ = run_generation(name, docs, questions, model, cs, ov, mode, k)
        gen_summary.append(summ)
        gen_all[name] = res
        print(f"  avg_score={summ['avg_score']}, citations={summ['citations_valid_pct']}%, "
              f"correct_source={summ['correct_source_pct']}%, refusal={summ['refusal_pct']}%, "
              f"ctx={summ['avg_context_chars']}, lat={summ['avg_latency_s']}s")

    (RESULT / "gen_results.json").write_text(
        json.dumps(gen_all, ensure_ascii=False, indent=2), encoding="utf-8")
    (RESULT / "gen_summary.json").write_text(
        json.dumps(gen_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # графики
    plot_hit_mrr(exp_df)
    plot_quality_vs_context(gen_summary)
    print("\nГрафики: hit4_by_chunk.png, quality_vs_context.png")

    # примеры
    examples = []
    for name in gen_names:
        for r in gen_all[name]:
            if r["qid"] in ("Q01", "Q11") and len(examples) < 6:
                examples.append((name, r))
    lines = ["# Примеры ответов ЛР9\n"]
    for name, r in examples:
        lines.append(f"\n## {name} / {r['qid']}\n")
        lines.append(f"**Вопрос:** {r['question']}\n")
        lines.append(f"**Retrieved:** {', '.join(r['retrieved_chunks'])}\n")
        lines.append(f"**Ответ:**\n\n```\n{r['answer']}\n```\n")
        lines.append(f"**Оценка:** score={r['evaluation']['score']}, "
                     f"citations={r['evaluation']['citations']}, "
                     f"refusal={r['evaluation']['refusal']}, latency={r['latency_s']}s\n")
    (RESULT / "examples.md").write_text("".join(lines), encoding="utf-8")
    print(f"Сохранено: {RESULT / 'examples.md'}")