"""ЛР № 13. Подсчёт показателей GEO-аудита из ручной разметки.

Готовый учебный стенд на стандартной библиотеке Python (без внешних зависимостей).
Скрипт читает CSV с ручной разметкой ответов ИИ-поисковых систем, проверяет
столбцы и дубли, считает метрики и создаёт summary.csv.

Метрики (считаются только среди status=ok, при нулевом знаменателе — «н/д»):
  - Mention Rate, %        = 100 × ответы с упоминанием / успешные ответы
  - Owned Citation Rate, % = 100 × ответы с цитатой офиц. домена / успешные ответы
  - Verified Claims, %     = 100 × верные факты / (верные + ложные + неподтверждённые)
  - False Claims, %        = 100 × ложные факты / все оценённые факты
  - Completion, %          = 100 × успешные ответы / все попытки

Отдельно считаются брендовые (intent=брендовый) и небрендовые (все прочие) запросы.
Скрипт НЕ подключается к поисковым системам и НЕ заменяет ручную проверку фактов.

Режимы запуска:
    python scripts/geo_audit.py data/responses.csv              # расчёт + summary.csv
    python scripts/geo_audit.py --eval                          # расчёт по data/responses.csv
    python scripts/geo_audit.py --self-test                    # 5 обязательных тестов программы
    python scripts/geo_audit.py --demo                         # демонстрация на учебном примере
"""
from __future__ import annotations

import csv
import io
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REQUIRED = {
    "query_id", "intent", "system", "run", "status",
    "brand_mentioned", "brand_cited", "claims_true",
    "claims_false", "claims_unknown",
}
VALID_STATUS = {"ok", "error", "unavailable"}

# Брендовые intents идут отдельным сегментом; всё прочее — небрендовое.
BRAND_INTENT = "брендовый"


# ---------------------------------------------------------------------------
# Чтение и валидация CSV
# ---------------------------------------------------------------------------

def read_rows(path: str | Path | io.IOBase) -> list[dict[str, str]]:
    """Читает responses.csv и валидирует структуру и значения.

    Принимает путь к файлу (str/Path) или уже открытый файлоподобный объект
    (io.StringIO) — последнее нужно для юнит-тестов.
    """
    if isinstance(path, (str, Path)):
        f = open(path, encoding="utf-8-sig", newline="")  # noqa: SIM115
        own = True
    else:
        f = path
        own = False
    try:
        reader = csv.DictReader(f)
        if not reader.fieldnames or REQUIRED - set(reader.fieldnames):
            raise ValueError("Нет столбцов: " + ", ".join(
                sorted(REQUIRED - set(reader.fieldnames or []))))
        rows = list(reader)
    finally:
        if own:
            f.close()
    if not rows:
        raise ValueError("Таблица пуста")

    seen: set[tuple[str, str, str]] = set()
    for idx, row in enumerate(rows, start=2):
        key = (row["query_id"], row["system"], row["run"])
        if key in seen:
            raise ValueError(f"Повтор уникального измерения: {key} (строка {idx})")
        seen.add(key)

        if row["status"] not in VALID_STATUS:
            raise ValueError(f"Строка {idx}: неверный status='{row['status']}'")
        if row["status"] == "ok":
            for flag in ("brand_mentioned", "brand_cited"):
                if row[flag] not in {"0", "1"}:
                    raise ValueError(
                        f"Строка {idx}: {flag} должен быть 0 или 1, получено '{row[flag]}'")
            for field in ("claims_true", "claims_false", "claims_unknown"):
                value = row[field]
                if not value.isdigit():
                    raise ValueError(f"Строка {idx}: {field} не число ('{value}')")
    return rows


# ---------------------------------------------------------------------------
# Расчёт метрик
# ---------------------------------------------------------------------------

def safe_pct(numerator: int, denominator: int) -> Any:
    """Процент с защитой от деления на ноль: при 0 знаменателе — 'н/д'."""
    return round(100 * numerator / denominator, 1) if denominator else "н/д"


def _segment(intent: str) -> str:
    """Брендовые vs небрендовые — обязательное разделение (методичка, раздел 3.2)."""
    return "брендовые" if intent == BRAND_INTENT else "небрендовые"


def calculate(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Считает метрики по (system × intent), по (system × сегмент) и по (system × ИТОГО).

    Для брендового intent детальный разрез совпадает с сегментом 'брендовые',
    поэтому он не дублируется (сегмент его покрывает). Небрендовые intents
    показываются и детально (информационный/коммерческий/...), и в сегменте
    'небрендовые'.
    """
    groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        # детальный разрез — только для небрендовых (для брендового совпадает с сегментом)
        if row["intent"] != BRAND_INTENT:
            groups[(row["system"], row["intent"])].append(row)
        # сегмент брендовые/небрендовые
        groups[(row["system"], _segment(row["intent"]))].append(row)
        # итог по системе
        groups[(row["system"], "ИТОГО")].append(row)

    result: list[dict[str, Any]] = []
    for (system, intent), block in sorted(groups.items()):
        ok = [r for r in block if r["status"] == "ok"]
        counts = {c: sum(int(r[c]) for r in ok)
                  for c in ("claims_true", "claims_false", "claims_unknown")}
        inspected = sum(counts.values())
        result.append({
            "system": system,
            "segment": intent,
            "attempts": len(block),
            "answered": len(ok),
            "completion_%": safe_pct(len(ok), len(block)),
            "mention_%": safe_pct(
                sum(int(r["brand_mentioned"]) for r in ok), len(ok)),
            "own_citation_%": safe_pct(
                sum(int(r["brand_cited"]) for r in ok), len(ok)),
            "verified_claim_%": safe_pct(counts["claims_true"], inspected),
            "false_claim_%": safe_pct(counts["claims_false"], inspected),
        })
    return result


# ---------------------------------------------------------------------------
# Сохранение и печать
# ---------------------------------------------------------------------------

def write_summary(summary: list[dict[str, Any]], out_path: str | Path) -> None:
    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


def print_summary(summary: list[dict[str, Any]], only_total: bool = False) -> None:
    print(f"{'system':12} {'segment':14} {'attempts':>8} {'answered':>8} "
          f"{'compl%':>7} {'mention%':>9} {'ownCite%':>9} {'verified%':>9} "
          f"{'false%':>7}")
    for row in summary:
        if only_total and row["segment"] != "ИТОГО":
            continue
        print(f"{row['system']:12} {row['segment']:14} {row['attempts']:>8} "
              f"{row['answered']:>8} {str(row['completion_%']):>7} "
              f"{str(row['mention_%']):>9} {str(row['own_citation_%']):>9} "
              f"{str(row['verified_claim_%']):>9} {str(row['false_claim_%']):>7}")


# ---------------------------------------------------------------------------
# Учебный пример (--demo) и 5 обязательных тестов (--self-test)
# ---------------------------------------------------------------------------

DEMO_CSV = """query_id,intent,system,run,status,brand_mentioned,brand_cited,claims_true,claims_false,claims_unknown
N01,брендовый,Поиск_A,1,ok,1,1,2,0,0
N02,брендовый,Поиск_A,1,ok,1,0,1,1,0
I01,информационный,Поиск_A,1,ok,0,0,1,0,1
N01,брендовый,Поиск_B,1,ok,1,1,2,0,0
N02,брендовый,Поиск_B,1,ok,0,0,1,0,1
I01,информационный,Поиск_B,1,unavailable,,,,,
"""


def _rows_from_text(text: str) -> list[dict[str, str]]:
    reader = csv.DictReader(io.StringIO(text))
    return list(reader)


def run_demo() -> int:
    """Демонстрация на учебном примере из методички (раздел 6.1)."""
    print("=== Демо на учебном примере из методички ===")
    rows = read_rows(io.StringIO(DEMO_CSV))
    summary = calculate(rows)
    print_summary(summary)
    print("\nФайл summary.csv НЕ записывается в демо-режиме (только печать).")
    print("Интерпретируйте сегменты отдельно: брендовые vs небрендовые!")
    return 0


def run_self_test() -> int:
    """5 обязательных тестов программы (методичка, раздел 6.3)."""
    tests = [
        ("T1: запуск на учебном примере создаёт summary с двумя 'ИТОГО'",
         _test_demo_runs),
        ("T2: удаление столбца query_id -> диагностическая ошибка",
         _test_missing_column),
        ("T3: дубликат (query_id, system, run) обнаруживается",
         _test_duplicate),
        ("T4: status=unavailable учитывается как попытка, но не как ответ",
         _test_unavailable),
        ("T5: группа без успешных ответов -> процент 'н/д'",
         _test_nd_zero_denominator),
    ]
    passed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  [PASS] {name}")
            passed += 1
        except AssertionError as e:
            print(f"  [FAIL] {name}: {e}")
        except Exception as e:  # noqa: BLE001
            print(f"  [FAIL] {name}: неожиданное исключение {type(e).__name__}: {e}")
    print(f"\n{passed}/{len(tests)}: обязательные тесты программы пройдены")
    return 0 if passed == len(tests) else 1


def _test_demo_runs() -> None:
    rows = read_rows(io.StringIO(DEMO_CSV))
    summary = calculate(rows)
    totals = [r for r in summary if r["segment"] == "ИТОГО"]
    assert len(totals) == 2, f"ожидалось 2 строки ИТОГО, получено {len(totals)}"
    # Поиск_A: 3 попытки, 3 ok; Поиск_B: 3 попытки, 2 ok (I01 unavailable)
    a = next(r for r in totals if r["system"] == "Поиск_A")
    b = next(r for r in totals if r["system"] == "Поиск_B")
    assert a["attempts"] == 3 and a["answered"] == 3
    assert b["attempts"] == 3 and b["answered"] == 2


def _test_missing_column() -> None:
    bad = DEMO_CSV.replace("query_id,", "id,")  # удалили обязательный столбец
    with pytest_raises(ValueError, "Нет столбцов"):
        read_rows(io.StringIO(bad))


def _test_duplicate() -> None:
    lines = DEMO_CSV.strip().split("\n")
    # дублируем первую строку данных (N01 Поиск_A run1)
    dup = "\n".join(lines[:2] + [lines[1]] + lines[2:]) + "\n"
    with pytest_raises(ValueError, "Повтор"):
        read_rows(io.StringIO(dup))


def _test_unavailable() -> None:
    rows = read_rows(io.StringIO(DEMO_CSV))
    summary = calculate(rows)
    b_total = next(r for r in summary if r["system"] == "Поиск_B"
                   and r["segment"] == "ИТОГО")
    # 3 попытки, 2 успешных -> Completion = 66.7%
    assert b_total["attempts"] == 3
    assert b_total["answered"] == 2
    assert b_total["completion_%"] == 66.7


def _test_nd_zero_denominator() -> None:
    # Все строки unavailable -> нет успешных ответов. Completion = 0.0%
    # (знаменатель — попытки = 2), а вот mention/citation/claims = 'н/д'
    # (их знаменатель — answered = 0).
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
    assert total["completion_%"] == 0.0, (
        f"completion должен быть 0.0 (0 успешных из 2 попыток), "
        f"получено {total['completion_%']}")
    assert total["mention_%"] == "н/д", (
        f"mention должен быть н/д (знаменатель answered=0), "
        f"получено {total['mention_%']}")
    assert total["own_citation_%"] == "н/д"
    assert total["verified_claim_%"] == "н/д"
    assert total["false_claim_%"] == "н/д"


# ---------------------------------------------------------------------------
# Вспомогательное: проверка ожидаемого исключения (без зависимости от pytest)
# ---------------------------------------------------------------------------

class _pytest_raises_ctx:
    def __init__(self, exc_type: type, contains: str = "") -> None:
        self.exc_type = exc_type
        self.contains = contains
        self.value: Exception | None = None

    def __enter__(self) -> "_pytest_raises_ctx":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        if exc_type is None:
            raise AssertionError(
                f"ожидалось исключение {self.exc_type.__name__}, но код не упал")
        if not issubclass(exc_type, self.exc_type):
            raise AssertionError(
                f"ожидалось {self.exc_type.__name__}, получено {exc_type.__name__}")
        if self.contains and self.contains not in str(exc_val):
            raise AssertionError(
                f"сообщение '{exc_val}' не содержит '{self.contains}'")
        self.value = exc_val  # type: ignore[assignment]
        return True


def pytest_raises(exc_type: type, contains: str = "") -> _pytest_raises_ctx:
    return _pytest_raises_ctx(exc_type, contains)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        return 0

    if args[0] == "--self-test":
        return run_self_test()
    if args[0] == "--demo":
        return run_demo()
    if args[0] == "--eval":
        src = Path(args[1]) if len(args) > 1 else Path("data/responses.csv")
        out = Path(args[2]) if len(args) > 2 else Path("results/summary.csv")
        rows = read_rows(src)
        summary = calculate(rows)
        out.parent.mkdir(parents=True, exist_ok=True)
        write_summary(summary, out)
        print(f"=== Расчёт метрик по {src} ===")
        print(f"Записей: {len(rows)} (успешных: "
              f"{sum(1 for r in rows if r['status']=='ok')})\n")
        print_summary(summary, only_total=False)
        print(f"\nСводка записана в {out}")
        print("Интерпретируйте сегменты отдельно: брендовые vs небрендовые!")
        return 0

    # По умолчанию: путь к CSV (как в листинге методички).
    src = Path(args[0])
    rows = read_rows(src)
    summary = calculate(rows)
    out = Path("summary.csv")
    write_summary(summary, out)
    for row in summary:
        if row["segment"] == "ИТОГО":
            print(row)
    print("Файл summary.csv записан. Интерпретируйте сегменты отдельно!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
