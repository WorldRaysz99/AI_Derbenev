"""ЛР № 13. Опциональная интеграция с реальной ИИ-поисковой системой (--real).

Скрипт прогоняет 20 запросов из data/queries.csv через ИИ-поисковую систему
(OpenAI-совместимый API с веб-поиском), сохраняет полные ответы в evidence/
и автоматически размечает базовые признаки (упоминание бренда, цитирование
домена). Финальную фактчекинг-разметку (claims_true/false/unknown) выполняет
человек — автоматика даёт только подсказку.

ВАЖНО: скрипт не заменяет ручную проверку фактов и не гарантирует
воспроизводимость (ответы стохастичны, зависят от даты/региона/модели).
Для зачёта нужны реальные записи; учебная отладка на сохранённых ответах
отмечается как ограничение.

Требует: pip install openai python-dotenv; .env с LLM_BASE_URL/LLM_API_KEY/LLM_MODEL.

Запуск:
    python scripts/adapter_llm.py                  # прогон по data/queries.csv
    python scripts/adapter_llm.py --dry-run        # печать плана без вызова API
"""
from __future__ import annotations

import csv
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    from openai import OpenAI  # type: ignore
except Exception:  # noqa: BLE001
    OpenAI = None  # type: ignore

try:
    from dotenv import load_dotenv  # type: ignore
    here = Path(__file__).resolve().parent.parent
    for cand in (here / ".env", here.parent / ".env"):
        if cand.exists():
            load_dotenv(cand)
            break
except Exception:  # noqa: BLE001
    pass

ROOT = Path(__file__).resolve().parent.parent
QUERIES = ROOT / "data" / "queries.csv"
EVIDENCE = ROOT / "evidence"
RESULTS = ROOT / "results"

# Варианты названия компании для автоматической детекции упоминания (подсказка!).
BRAND_PATTERNS = [
    r"positive\s+technologies",
    r"позитив\s+текнолоджис",
    r"\bпозитив\b",
    r"ptsecurity",
    r"maxpatrol",
    r"pt\s+nad",
    r"pt\s+application\s+firewall",
]
OWNED_DOMAIN_RE = re.compile(r"ptsecurity\.(com|ru)", re.IGNORECASE)


def detect_mention(text: str) -> int:
    low = text.lower()
    return 1 if any(re.search(p, low) for p in BRAND_PATTERNS) else 0


def detect_citation(text: str, urls: list[str]) -> int:
    # Цитирование = URL официального домена показан сервисом
    for u in urls:
        if OWNED_DOMAIN_RE.search(u):
            return 1
    return 0


def load_queries() -> list[dict[str, str]]:
    with open(QUERIES, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def run_query(client: Any, model: str, query: str) -> dict[str, Any]:
    """Один запрос к ИИ-поисковой системе. Возвращает ответ, ссылки, статус."""
    start = time.perf_counter()
    try:
        # web_search_preview — инструмент веб-поиска OpenAI-совместимого API.
        # Для LM Studio/других провайдеров может не поддерживаться; тогда статус=error.
        resp = client.responses.create(
            model=model,
            input=query,
            tools=[{"type": "web_search_preview"}],
        )
    except Exception as e:  # noqa: BLE001
        return {"status": "error", "error": str(e), "latency_s": round(time.perf_counter() - start, 2)}
    text = resp.output_text if hasattr(resp, "output_text") else str(resp)
    urls: list[str] = []
    # Извлекаем URL из аннотаций, если они есть
    try:
        for item in getattr(resp, "output", []) or []:
            for ann in getattr(item, "annotations", []) or []:
                url = getattr(ann, "url", None) or getattr(ann, "uri", None)
                if url:
                    urls.append(url)
    except Exception:  # noqa: BLE001
        pass
    return {
        "status": "ok",
        "answer": text,
        "source_urls": urls,
        "brand_mentioned": detect_mention(text),
        "brand_cited": detect_citation(text, urls),
        "latency_s": round(time.perf_counter() - start, 2),
    }


def main() -> int:
    args = sys.argv[1:]
    dry = "--dry-run" in args

    queries = load_queries()
    print(f"Загружено запросов: {len(queries)}")

    if dry:
        print("\n=== --dry-run: план прогона ===")
        for q in queries:
            print(f"  {q['code']:4} [{q['intent']:14}] {q['query']}")
        print("\nДля реального прогона: pip install openai python-dotenv, "
              "заполните .env и уберите --dry-run.")
        return 0

    if OpenAI is None:
        print("Пакет openai не установлен. Выполните: pip install -r requirements.txt")
        return 1
    base = os.getenv("LLM_BASE_URL")
    key = os.getenv("LLM_API_KEY")
    model = os.getenv("LLM_MODEL")
    if not all([base, key, model]):
        print("В .env не заданы LLM_BASE_URL/LLM_API_KEY/LLM_MODEL. "
              "Скопируйте .env.example в .env и заполните.")
        return 1

    EVIDENCE.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    client = OpenAI(base_url=base, api_key=key)
    ts = datetime.now().strftime("%Y-%m-%dT%H:%M%z")
    protocol: list[dict[str, Any]] = []

    print(f"\n=== Прогон через {model} ({base}) ===")
    for q in queries:
        print(f"  {q['code']:4} ... ", end="", flush=True)
        res = run_query(client, model, q["query"])
        # Сохраняем полный ответ
        ans_file = EVIDENCE / f"{q['code']}_{q['intent']}.txt"
        with open(ans_file, "w", encoding="utf-8") as f:
            f.write(f"# query_id: {q['code']}\n# intent: {q['intent']}\n"
                    f"# query: {q['query']}\n# checked_at: {ts}\n"
                    f"# model: {model}\n# status: {res['status']}\n\n"
                    f"{res.get('answer', res.get('error', ''))}\n\n"
                    f"--- source_urls ---\n" + "\n".join(res.get("source_urls", [])))
        protocol.append({
            "query_id": q["code"], "intent": q["intent"], "system": model,
            "run": "1", "status": res["status"],
            "checked_at": ts, "search_mode": "web", "region": "RU",
            "model_version": model, "answer_file": str(ans_file),
            "source_urls": "|".join(res.get("source_urls", [])),
            "brand_mentioned": res.get("brand_mentioned", ""),
            "brand_cited": res.get("brand_cited", ""),
            "claims_true": "", "claims_false": "", "claims_unknown": "",
            "latency_s": res.get("latency_s"),
        })
        print(f"status={res['status']} mention={res.get('brand_mentioned','-')} "
              f"cite={res.get('brand_cited','-')} ({res.get('latency_s','-')}s)")

    # Сохраняем протокол (без claims — их заполняет человек)
    proto_path = RESULTS / "real_protocol.json"
    with open(proto_path, "w", encoding="utf-8") as f:
        json.dump({"model": model, "base_url": base, "checked_at": ts,
                   "protocol": protocol}, f, ensure_ascii=False, indent=2)
    print(f"\nПротокол: {proto_path}")
    print("Полные ответы: evidence/*.txt")
    print("\nВАЖНО: claims_true/false/unknown и финальное brand_mentioned/brand_cited "
          "заполняет ЧЕЛОВЕК. Автодетекция — только подсказка (методичка, раздел 4.3).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
