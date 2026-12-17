"""ЛР № 13. Построение диаграмм GEO-аудита из summary.csv.

Готовит 3 диаграммы (методичка, раздел 9 требует 2–3):
  1. Метрики по категориям запросов (для каждой системы)
  2. Брендовые vs небрендовые (сравнение систем)
  3. Метрики по системам (итоговые)

Требует matplotlib (pip install matplotlib). При отсутствии — сообщает, как
установить. Все подписи и легенды — на русском, с корректным шрифтом.

Запуск:
    python scripts/charts.py                          # по умолчанию results/summary.csv
    python scripts/charts.py results/summary.csv      # явный путь
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any

# Кириллица в matplotlib
import matplotlib.font_manager as fm
for _font in (
    "/usr/share/fonts/truetype/chinese/NotoSansSC-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
):
    if Path(_font).exists():
        fm.fontManager.addfont(_font)

import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Noto Sans SC"]
plt.rcParams["axes.unicode_minus"] = False

METRICS = ["mention_%", "own_citation_%", "verified_claim_%", "false_claim_%", "completion_%"]
METRIC_LABELS = {
    "mention_%": "Mention, %",
    "own_citation_%": "Own Citation, %",
    "verified_claim_%": "Verified, %",
    "false_claim_%": "False, %",
    "completion_%": "Completion, %",
}
CATEGORIES = ["брендовые", "небрендовые", "информационный", "коммерческий",
              "сравнительный", "риски и доверие"]


def load_summary(path: str | Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _to_float(v: Any) -> float:
    """'н/д' -> 0.0 для построения; число -> float."""
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def chart_by_category(rows: list[dict[str, str]], out: Path) -> None:
    """Диаграмма 1: метрики по категориям (две системы рядом)."""
    systems = sorted({r["system"] for r in rows})
    # Берём только детальные категории + сегменты брендовые/небрендовые
    segs = [s for s in CATEGORIES if any(r["segment"] == s for r in rows)]
    fig, ax = plt.subplots(figsize=(12, 6), constrained_layout=True)
    width = 0.35
    x = range(len(segs))
    for i, sys_name in enumerate(systems):
        vals = []
        for seg in segs:
            row = next((r for r in rows if r["system"] == sys_name
                        and r["segment"] == seg), None)
            vals.append(_to_float(row["mention_%"]) if row else 0.0)
        ax.bar([xi + i * width for xi in x], vals, width, label=f"{sys_name}: Mention %")
    ax.set_xticks([xi + width / 2 for xi in x])
    ax.set_xticklabels(segs, rotation=20, ha="right")
    ax.set_ylabel("Mention Rate, %")
    ax.set_title("Mention Rate по категориям запросов и системам")
    ax.set_ylim(0, 110)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(out, dpi=120)
    plt.close(fig)


def chart_brand_vs_nonbrand(rows: list[dict[str, str]], out: Path) -> None:
    """Диаграмма 2: брендовые vs небрендовые — все 5 метрик, по системам."""
    systems = sorted({r["system"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)
    for ax, seg in zip(axes, ["брендовые", "небрендовые"]):
        x = range(len(METRICS))
        width = 0.35
        for i, sys_name in enumerate(systems):
            row = next((r for r in rows if r["system"] == sys_name
                        and r["segment"] == seg), None)
            vals = [_to_float(row[m]) if row else 0.0 for m in METRICS]
            ax.bar([xi + i * width for xi in x], vals, width, label=sys_name)
        ax.set_xticks([xi + width / 2 for xi in x])
        ax.set_xticklabels([METRIC_LABELS[m] for m in METRICS], rotation=20, ha="right")
        ax.set_ylabel("%")
        ax.set_title(f"{'Брендовые' if seg=='брендовые' else 'Небрендовые'} запросы")
        ax.set_ylim(0, 110)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Брендовые vs небрендовые: метрики по системам", fontsize=13)
    fig.savefig(out, dpi=120)
    plt.close(fig)


def chart_by_system(rows: list[dict[str, str]], out: Path) -> None:
    """Диаграмма 3: итоговые метрики по системам (сегмент ИТОГО)."""
    totals = [r for r in rows if r["segment"] == "ИТОГО"]
    systems = [r["system"] for r in totals]
    fig, ax = plt.subplots(figsize=(11, 6), constrained_layout=True)
    x = range(len(METRICS))
    width = 0.35
    for i, row in enumerate(totals):
        vals = [_to_float(row[m]) for m in METRICS]
        ax.bar([xi + i * width for xi in x], vals, width,
               label=f"{row['system']} (N={row['answered']}/{row['attempts']})")
    ax.set_xticks([xi + width / 2 for xi in x])
    ax.set_xticklabels([METRIC_LABELS[m] for m in METRICS], rotation=20, ha="right")
    ax.set_ylabel("%")
    ax.set_title("Итоговые метрики GEO-аудита по системам")
    ax.set_ylim(0, 110)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(out, dpi=120)
    plt.close(fig)


def main() -> int:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/summary.csv")
    out_dir = Path("results/charts")
    out_dir.mkdir(parents=True, exist_ok=True)
    if not src.exists():
        print(f"Не найден {src}. Сначала запустите: "
              f"python scripts/geo_audit.py --eval data/responses.csv results/summary.csv")
        return 1
    rows = load_summary(src)
    chart_by_category(rows, out_dir / "01_by_category.png")
    chart_brand_vs_nonbrand(rows, out_dir / "02_brand_vs_nonbrand.png")
    chart_by_system(rows, out_dir / "03_by_system.png")
    print(f"3 диаграммы сохранены в {out_dir}/:")
    for p in sorted(out_dir.glob("*.png")):
        print(f"  {p.name} ({p.stat().st_size} байт)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
