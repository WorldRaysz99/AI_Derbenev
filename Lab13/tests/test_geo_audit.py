"""Тесты GEO-аудита ЛР № 13 (pytest).

Запуск:
    python -m pytest tests/test_geo_audit.py -v

Покрывает 5 обязательных тестов программы (методичка, раздел 6.3) и
дополнительные инварианты расчёта метрик.
"""
import io
import sys
from pathlib import Path

# Добавляем scripts/ в путь импорта.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import geo_audit  # noqa: E402
from geo_audit import (  # noqa: E402
    DEMO_CSV, calculate, read_rows, safe_pct, _segment, BRAND_INTENT,
)

import pytest  # noqa: E402


# --- T1: запуск на учебном примере создаёт summary с двумя 'ИТОГО' -----------

def test_t1_demo_creates_summary():
    rows = read_rows(io.StringIO(DEMO_CSV))
    summary = calculate(rows)
    totals = [r for r in summary if r["segment"] == "ИТОГО"]
    assert len(totals) == 2
    a = next(r for r in totals if r["system"] == "Поиск_A")
    b = next(r for r in totals if r["system"] == "Поиск_B")
    assert a["attempts"] == 3 and a["answered"] == 3
    assert b["attempts"] == 3 and b["answered"] == 2  # I01 unavailable


# --- T2: удаление столбца query_id -> диагностическая ошибка -----------------

def test_t2_missing_column_raises():
    bad = DEMO_CSV.replace("query_id,", "id,")
    with pytest.raises(ValueError, match="Нет столбцов"):
        read_rows(io.StringIO(bad))


# --- T3: дубликат (query_id, system, run) обнаруживается ---------------------

def test_t3_duplicate_detected():
    lines = DEMO_CSV.strip().split("\n")
    dup = "\n".join(lines[:2] + [lines[1]] + lines[2:]) + "\n"
    with pytest.raises(ValueError, match="Повтор"):
        read_rows(io.StringIO(dup))


# --- T4: status=unavailable учитывается как попытка, но не как ответ ---------

def test_t4_unavailable_counts_as_attempt_only():
    rows = read_rows(io.StringIO(DEMO_CSV))
    summary = calculate(rows)
    b = next(r for r in summary if r["system"] == "Поиск_B"
             and r["segment"] == "ИТОГО")
    assert b["attempts"] == 3
    assert b["answered"] == 2
    assert b["completion_%"] == 66.7


# --- T5: группа без успешных ответов -> процент 'н/д' ------------------------

def test_t5_zero_denominator_is_nd():
    csv_text = (
        "query_id,intent,system,run,status,brand_mentioned,brand_cited,"
        "claims_true,claims_false,claims_unknown\n"
        "N01,брендовый,Поиск_A,1,unavailable,,,,,\n"
        "N02,брендовый,Поиск_A,1,unavailable,,,,,\n"
    )
    rows = read_rows(io.StringIO(csv_text))
    summary = calculate(rows)
    total = next(r for r in summary if r["segment"] == "ИТОГО")
    assert total["answered"] == 0
    # completion: 0 успешных из 2 попыток = 0.0 (знаменатель — попытки)
    assert total["completion_%"] == 0.0
    # mention/citation/claims: знаменатель answered=0 -> 'н/д'
    assert total["mention_%"] == "н/д"
    assert total["own_citation_%"] == "н/д"
    assert total["verified_claim_%"] == "н/д"
    assert total["false_claim_%"] == "н/д"


# --- Дополнительные инварианты -----------------------------------------------

def test_safe_pct_zero_denominator():
    assert safe_pct(5, 0) == "н/д"
    assert safe_pct(0, 0) == "н/д"


def test_safe_pct_normal():
    assert safe_pct(1, 4) == 25.0
    assert safe_pct(2, 3) == 66.7


def test_segment_brand_vs_nonbrand():
    assert _segment(BRAND_INTENT) == "брендовые"
    assert _segment("информационный") == "небрендовые"
    assert _segment("коммерческий") == "небрендовые"


def test_invalid_status_raises():
    csv_text = (
        "query_id,intent,system,run,status,brand_mentioned,brand_cited,"
        "claims_true,claims_false,claims_unknown\n"
        "N01,брендовый,Поиск_A,1,weird,1,1,1,0,0\n"
    )
    with pytest.raises(ValueError, match="неверный status"):
        read_rows(io.StringIO(csv_text))


def test_invalid_flag_raises():
    csv_text = (
        "query_id,intent,system,run,status,brand_mentioned,brand_cited,"
        "claims_true,claims_false,claims_unknown\n"
        "N01,брендовый,Поиск_A,1,ok,2,1,1,0,0\n"  # brand_mentioned=2
    )
    with pytest.raises(ValueError, match="brand_mentioned"):
        read_rows(io.StringIO(csv_text))


def test_non_numeric_claims_raises():
    csv_text = (
        "query_id,intent,system,run,status,brand_mentioned,brand_cited,"
        "claims_true,claims_false,claims_unknown\n"
        "N01,брендовый,Поиск_A,1,ok,1,1,abc,0,0\n"
    )
    with pytest.raises(ValueError, match="claims_true"):
        read_rows(io.StringIO(csv_text))


def test_brand_segment_higher_mention_than_nonbrand():
    """Брендовые запросы должны давать >= Mention, чем небрендовые (методичка 3.2)."""
    rows = read_rows(io.StringIO(DEMO_CSV))
    summary = calculate(rows)
    a_brand = next(r for r in summary if r["system"] == "Поиск_A"
                   and r["segment"] == "брендовые")
    a_nonbrand = next(r for r in summary if r["system"] == "Поиск_A"
                      and r["segment"] == "небрендовые")
    assert a_brand["mention_%"] >= a_nonbrand["mention_%"]


def test_real_responses_csv_valid():
    """data/responses.csv проходит валидацию и даёт разумные метрики."""
    root = Path(__file__).resolve().parent.parent
    rows = read_rows(root / "data" / "responses.csv")
    assert len(rows) >= 40, "должно быть минимум 40 наблюдений (20×2)"
    summary = calculate(rows)
    totals = [r for r in summary if r["segment"] == "ИТОГО"]
    assert len(totals) == 2  # Поиск_A и Поиск_B


def test_queries_csv_has_20():
    """queries.csv содержит ровно 20 запросов (5 категорий × 4)."""
    import csv
    root = Path(__file__).resolve().parent.parent
    with open(root / "data" / "queries.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 20
    intents = {r["intent"] for r in rows}
    assert intents == {"брендовый", "информационный", "коммерческий",
                       "сравнительный", "риски и доверие"}


def test_facts_csv_at_least_10():
    """facts.csv содержит не менее 10 проверяемых фактов."""
    import csv
    root = Path(__file__).resolve().parent.parent
    with open(root / "data" / "facts.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) >= 10
