"""Подготовка данных ЛР9: склейка корпуса ЛР7 в 8 длинных документов + 20 вопросов."""
import json
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent
LAB9 = SCRIPT.parent
ROOT = LAB9.parent
LAB7_CORPUS = ROOT / "Lab7" / "data" / "corpus.json"
LAB8_QUERIES = ROOT / "Lab8" / "data" / "rag_questions.json"

DATA = LAB9 / "data"
DATA.mkdir(parents=True, exist_ok=True)

def short_to_long(doc_id: str) -> str:
    """d01..d05 -> long_01, d06..d10 -> long_02, ..."""
    n = int(doc_id[1:])
    return f"long_{(n - 1) // 5 + 1:02d}"

def main():
    corpus = json.loads(LAB7_CORPUS.read_text(encoding="utf-8"))["documents"]
    by_id = {d["id"]: d for d in corpus}

    # Склеиваем по 5 коротких в один длинный
    groups = {}
    for d in corpus:
        lid = short_to_long(d["id"])
        groups.setdefault(lid, []).append(d)

    long_docs = []
    for lid in sorted(groups):
        parts = groups[lid]
        text = " ".join(p["text"] for p in parts)
        long_docs.append({
            "doc_id": lid,
            "title": f"Раздел ИБ {lid}",
            "text": text,
            "source": f"corpus_long/{lid}",
            "category": "mixed",
            "contains": [p["id"] for p in parts],
        })
    (DATA / "corpus_long.json").write_text(
        json.dumps({"documents": long_docs}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"corpus_long.json: {len(long_docs)} документов")

    # Вопросы: 15 из ЛР8 + 5 новых
    q15 = json.loads(LAB8_QUERIES.read_text(encoding="utf-8"))["questions"]
    new_q = [
        {"id": "Q16", "question": "Какие требования предъявляются к сложности паролей?",
         "expected_sources": ["d05"], "has_answer": True, "type": "direct"},
        {"id": "Q17", "question": "Что делать с учётными записями уволенных сотрудников?",
         "expected_sources": ["d04"], "has_answer": True, "type": "direct"},
        {"id": "Q18", "question": "Какие правила действуют для удалённого доступа сотрудников?",
         "expected_sources": ["d18"], "has_answer": True, "type": "direct"},
        {"id": "Q19", "question": "Что такое схема резервного копирования 3-2-1?",
         "expected_sources": ["d09"], "has_answer": True, "type": "direct"},
        {"id": "Q20", "question": "Как проверять подозрительные ссылки в письмах?",
         "expected_sources": ["d40"], "has_answer": True, "type": "direct"},
    ]
    all_q = q15 + new_q

    # Пересчёт эталонов: короткие doc_id -> длинные
    for q in all_q:
        if q["has_answer"] and q.get("expected_sources"):
            long_ids = sorted({short_to_long(s) for s in q["expected_sources"]})
            q["expected_long_ids"] = long_ids
        else:
            q["expected_long_ids"] = []

    (DATA / "questions_20.json").write_text(
        json.dumps({"questions": all_q}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"questions_20.json: {len(all_q)} вопросов")
    print("  answerable:", sum(1 for q in all_q if q["has_answer"]))
    print("  non-answerable:", sum(1 for q in all_q if not q["has_answer"]))
    for q in all_q[:5]:
        print(f"  {q['id']}: long={q['expected_long_ids']}")

if __name__ == "__main__":
    main()