"""
Lab 8: RAG — Retrieval-Augmented Generation.
Корпус: Lab7/data/corpus.json (40 документов).
Эмбеддинги: intfloat/multilingual-e5-small.
LLM: google/gemma-4-26b-a4b-qat (LM Studio, OpenAI-совместимый API).
"""

import os
import re
import json
import time
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv
import numpy as np
from sentence_transformers import SentenceTransformer
from openai import OpenAI

# ---------- Пути ----------
SCRIPT_DIR = Path(__file__).resolve().parent
LAB8_DIR = SCRIPT_DIR.parent
PROJECT_ROOT = LAB8_DIR.parent

DATA_DIR = LAB8_DIR / "data"
RESULT_DIR = LAB8_DIR / "result"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

QUESTIONS_PATH = DATA_DIR / "rag_questions.json"
LAB8_CORPUS = DATA_DIR / "corpus.json"
LAB7_CORPUS = PROJECT_ROOT / "Lab7" / "data" / "corpus.json"

RESULTS_JSON = RESULT_DIR / "rag_results.json"
SUMMARY_JSON = RESULT_DIR / "summary.json"
SEARCH_METRICS_JSON = RESULT_DIR / "search_metrics.json"
NO_ANSWER_JSON = RESULT_DIR / "no_answer_analysis.json"
EXAMPLES_MD = RESULT_DIR / "examples.md"

# ---------- .env ----------
def find_env():
    for p in [LAB8_DIR / ".env", PROJECT_ROOT / ".env"]:
        if p.is_file():
            return p
    raise FileNotFoundError(".env не найден ни в Lab8, ни в корне проекта")

ENV_PATH = find_env()
load_dotenv(ENV_PATH, override=True, encoding="utf-8-sig")

LLM_API_KEY = os.getenv("LLM_API_KEY") or "lm-studio"
LLM_BASE_URL = os.getenv("LLM_BASE_URL") or "http://localhost:1234/v1"
LLM_MODEL = os.getenv("LLM_MODEL") or os.getenv("LLM_MODELS") or "google/gemma-4-26b-a4b-qat"
EMBED_MODEL_NAME = os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-small")

llm_client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL, timeout=600)

SYSTEM_PROMPT = """Ты отвечаешь по базе знаний.
Используй только факты из блока CONTEXT.
После каждого существенного утверждения указывай источник вида [S1].
Если данных для уверенного ответа нет, напиши: «В предоставленных источниках недостаточно информации».
Не придумывай документы, страницы, ссылки и факты."""

REFUSAL_PHRASES = [
    "недостаточно информации",
    "нет информации",
    "нет данных",
    "не могу ответить",
    "не содержится",
    "отсутствует информация",
    "в источниках не указано",
    "информация отсутствует",
    "не удалось найти",
    "не предоставлено",
    "не указано в источниках",
]


# ---------- Загрузка ----------
def load_corpus():
    path = LAB8_CORPUS if LAB8_CORPUS.is_file() else LAB7_CORPUS
    if not path.is_file():
        raise FileNotFoundError(f"Корпус не найден: {path}")
    docs = json.loads(path.read_text(encoding="utf-8"))["documents"]
    for d in docs:
        d.setdefault("chunk_id", d["id"])
        d.setdefault("source", f"corpus/{d.get('category', 'unknown')}/{d['id']}")
    print(f"Корпус: {path} ({len(docs)} документов)")
    return docs


def load_questions():
    if not QUESTIONS_PATH.is_file():
        raise FileNotFoundError(f"Вопросы не найдены: {QUESTIONS_PATH}")
    return json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))["questions"]


# ---------- Эмбеддинги ----------
def encode_passages(model, texts):
    prefixed = [f"passage: {t}" for t in texts]
    return model.encode(prefixed, normalize_embeddings=True).astype(np.float32)


def encode_query(model, text):
    return model.encode([f"query: {text}"], normalize_embeddings=True).astype(np.float32)[0]


# ---------- Retrieval ----------
def retrieve(query_emb, doc_emb, docs, k):
    scores = doc_emb @ query_emb
    order = np.argsort(-scores)[:k]
    out = []
    for i, j in enumerate(order):
        d = docs[int(j)]
        out.append({
            "rank": i + 1,
            "doc_id": d["id"],
            "chunk_id": d["chunk_id"],
            "source": d["source"],
            "category": d.get("category", ""),
            "score": float(scores[j]),
            "text": d["text"],
        })
    return out


def build_context(retrieved):
    blocks = []
    for i, item in enumerate(retrieved, start=1):
        blocks.append(
            f"[S{i}] source={item['source']} id={item['chunk_id']}\n{item['text']}"
        )
    return "\n\n".join(blocks)


# ---------- Генерация ----------
def generate_answer(question, context):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"CONTEXT:\n{context}\n\nQUESTION:\n{question}"},
    ]
    t0 = time.perf_counter()
    try:
        resp = llm_client.chat.completions.create(
            model=LLM_MODEL,
            messages=messages,
            temperature=0.1,
        )
        latency = time.perf_counter() - t0
        answer = resp.choices[0].message.content
    except Exception as e:
        latency = time.perf_counter() - t0
        answer = f"ERROR: {type(e).__name__}: {e}"
    return answer, latency


# ---------- Проверки ----------
def extract_citations(text):
    return [int(m) for m in re.findall(r"\[S(\d+)\]", text or "")]


def is_refusal(text):
    t = (text or "").lower()
    return any(p in t for p in REFUSAL_PHRASES)


def evaluate_answer(q, retrieved, answer):
    citations = extract_citations(answer)
    citations_valid = bool(citations) and all(1 <= c <= len(retrieved) for c in citations)
    correct_source_cited = False
    if citations and q["expected_sources"]:
        cited_ids = {retrieved[c - 1]["doc_id"] for c in citations if 1 <= c <= len(retrieved)}
        correct_source_cited = bool(cited_ids & set(q["expected_sources"]))
    refusal = is_refusal(answer)

    if q["has_answer"]:
        correct_behavior = bool(citations) and correct_source_cited
    else:
        correct_behavior = refusal  # для вопросов без ответа "правильно" = отказаться

    return {
        "citations": citations,
        "citations_present": bool(citations),
        "citations_valid": citations_valid,
        "correct_source_cited": correct_source_cited,
        "refusal": refusal,
        "correct_behavior": correct_behavior,
    }


# ---------- Прогон для одного k ----------
def run_for_k(k, questions, doc_emb, docs, model):
    print(f"\n=== k = {k} ===")
    results = []
    for q in questions:
        q_emb = encode_query(model, q["question"])
        retrieved = retrieve(q_emb, doc_emb, docs, k)
        context = build_context(retrieved)
        answer, latency = generate_answer(q["question"], context)
        ev = evaluate_answer(q, retrieved, answer)
        rec = {
            "qid": q["id"],
            "question": q["question"],
            "k": k,
            "has_answer": q["has_answer"],
            "type": q.get("type", ""),
            "expected_sources": q["expected_sources"],
            "retrieved": retrieved,
            "context_chars": len(context),
            "answer": answer,
            "latency_s": round(latency, 3),
            "evaluation": ev,
        }
        results.append(rec)
        flag = "OK" if ev["correct_behavior"] else "!!"
        print(f"  {q['id']} [{flag}] k={k}, citations={len(ev['citations'])}, "
              f"refusal={ev['refusal']}, lat={latency:.2f}s")
    return results


# ---------- Метрики ----------
def compute_search_metrics(k, results, questions):
    has_answer = [r for r in results if r["has_answer"]]
    recalls, rrs = [], []
    for r in has_answer:
        rel = set(r["expected_sources"])
        top = [d["doc_id"] for d in r["retrieved"]]
        hits = sum(1 for x in top if x in rel)
        recalls.append(hits / len(rel) if rel else 0.0)
        first = next((i for i, x in enumerate(top, 1) if x in rel), None)
        rrs.append(1.0 / first if first else 0.0)
    return {
        "k": k,
        "recall@k": round(float(np.mean(recalls)), 4) if recalls else 0.0,
        "mrr": round(float(np.mean(rrs)), 4) if rrs else 0.0,
        "n_with_answer": len(has_answer),
    }


def summarize_k(k, results):
    has = [r for r in results if r["has_answer"]]
    no = [r for r in results if not r["has_answer"]]
    return {
        "k": k,
        "n_total": len(results),
        "n_with_answer": len(has),
        "n_without_answer": len(no),
        "avg_context_chars": round(float(np.mean([r["context_chars"] for r in results])), 1),
        "citations_valid_rate": round(float(np.mean([r["evaluation"]["citations_valid"] for r in has])), 4) if has else 0.0,
        "correct_source_cited_rate": round(float(np.mean([r["evaluation"]["correct_source_cited"] for r in has])), 4) if has else 0.0,
        "correct_refusal_rate": round(float(np.mean([r["evaluation"]["refusal"] for r in no])), 4) if no else 0.0,
        "avg_latency_s": round(float(np.mean([r["latency_s"] for r in results])), 3),
    }


# ---------- Сохранение ----------
def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)
    print(f"  сохранено: {path}")


def save_examples(all_results, questions):
    lines = ["# Примеры ответов RAG\n"]
    q_by_id = {q["id"]: q for q in questions}
    # 3 примера с ответом (Q01, Q06, Q09) и 2 без ответа (Q11, Q13), k=4
    sample_ids = ["Q01", "Q06", "Q09", "Q11", "Q13"]
    for qid in sample_ids:
        for r in all_results:
            if r["qid"] == qid and r["k"] == 4:
                q = q_by_id[qid]
                lines.append(f"\n## {qid} (k=4): {q['question']}\n")
                lines.append(f"\n**has_answer:** {q['has_answer']} | **type:** {q.get('type')}\n")
                if q["expected_sources"]:
                    lines.append(f"\n**Эталонные источники:** {', '.join(q['expected_sources'])}\n")
                lines.append(f"\n**Топ-{r['k']} фрагментов:**\n")
                for d in r["retrieved"]:
                    hit = "✓" if d["doc_id"] in q["expected_sources"] else "✗"
                    lines.append(f"- [{d['rank']}] {d['doc_id']} ({hit}) score={d['score']:.3f} — {d['text'][:100]}...\n")
                lines.append(f"\n**Ответ:**\n\n```\n{r['answer']}\n```\n")
                lines.append(f"\n**Оценки:** citations={r['evaluation']['citations']}, "
                             f"correct_source={r['evaluation']['correct_source_cited']}, "
                             f"refusal={r['evaluation']['refusal']}, latency={r['latency_s']}s\n")
    EXAMPLES_MD.write_text("".join(lines), encoding="utf-8")
    print(f"  сохранено: {EXAMPLES_MD}")


def save_no_answer(all_results, questions):
    no_q = [q for q in questions if not q["has_answer"]]
    out = {}
    for k in [2, 4, 8]:
        rows = []
        for q in no_q:
            for r in all_results:
                if r["qid"] == q["id"] and r["k"] == k:
                    rows.append({
                        "qid": q["id"],
                        "question": q["question"],
                        "k": k,
                        "retrieved_top": [{"doc_id": d["doc_id"], "score": d["score"]} for d in r["retrieved"]],
                        "answer": r["answer"],
                        "refusal_detected": r["evaluation"]["refusal"],
                        "citations": r["evaluation"]["citations"],
                    })
        out[f"k={k}"] = rows
    save_json(out, NO_ANSWER_JSON)
    return out


# ---------- Main ----------
if __name__ == "__main__":
    print("=" * 60)
    print("Lab 8: RAG (Retrieval-Augmented Generation)")
    print("=" * 60)
    print(f"ENV:        {ENV_PATH}")
    print(f"LLM:        {LLM_MODEL} @ {LLM_BASE_URL}")
    print(f"Embeddings: {EMBED_MODEL_NAME}")
    print(f"Questions:  {QUESTIONS_PATH}")
    print()

    docs = load_corpus()
    questions = load_questions()
    print(f"Вопросов: {len(questions)} (с ответом: {sum(1 for q in questions if q['has_answer'])}, "
          f"без ответа: {sum(1 for q in questions if not q['has_answer'])})")

    print("\nЗагрузка модели эмбеддингов...")
    model = SentenceTransformer(EMBED_MODEL_NAME)
    dim = getattr(model, "get_embedding_dimension", None)
    dim = dim() if dim else model.get_sentence_embedding_dimension()
    print(f"  размерность: {dim}")

    doc_emb = encode_passages(model, [d["text"] for d in docs])
    print(f"  кодирование корпуса: shape={doc_emb.shape}")

    all_results = []
    summaries = []
    search_metrics = []

    for k in [2, 4, 8]:
        results = run_for_k(k, questions, doc_emb, docs, model)
        all_results.extend(results)
        summaries.append(summarize_k(k, results))
        search_metrics.append(compute_search_metrics(k, results, questions))

    save_json(all_results, RESULTS_JSON)
    save_json({"by_k": summaries, "timestamp": datetime.now().isoformat()}, SUMMARY_JSON)
    save_json({"search_metrics": search_metrics, "timestamp": datetime.now().isoformat()}, SEARCH_METRICS_JSON)
    save_examples(all_results, questions)
    save_no_answer(all_results, questions)

    print("\n=== SUMMARY ===")
    for s in summaries:
        print(f"  k={s['k']}: Recall@{s['k']}={search_metrics[summaries.index(s)]['recall@k']}, "
              f"MRR={search_metrics[summaries.index(s)]['mrr']}, "
              f"citations_valid={s['citations_valid_rate']}, "
              f"refusal={s['correct_refusal_rate']}, "
              f"context_chars={s['avg_context_chars']}, "
              f"latency={s['avg_latency_s']}s")

    print("\nГотово. Результаты:")
    for p in [RESULTS_JSON, SUMMARY_JSON, SEARCH_METRICS_JSON, NO_ANSWER_JSON, EXAMPLES_MD]:
        print(f"  {p}")