"""
Lab 5: Развёртывание и исследование локальной LLM.
Работает через LM Studio (OpenAI-совместимый API на localhost).
"""

import os
import json
import time
import csv
import threading
import subprocess
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv
from openai import OpenAI
import psutil

# ---------- Пути ----------
SCRIPT_DIR = Path(__file__).resolve().parent
LAB5_DIR = SCRIPT_DIR.parent
PROJECT_ROOT = LAB5_DIR.parent

RESULT_DIR = LAB5_DIR / "result"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

BENCHMARK_CSV = RESULT_DIR / "benchmark.csv"
RESOURCES_JSON = RESULT_DIR / "resources.json"
RESULTS_JSON = RESULT_DIR / "results.json"
EXAMPLES_MD = RESULT_DIR / "examples.md"
TEMP_MD = RESULT_DIR / "temperature.md"

# ---------- Загрузка .env ----------
def find_env():
    for p in [LAB5_DIR / ".env", PROJECT_ROOT / ".env"]:
        if p.is_file():
            return p
    raise FileNotFoundError(f".env не найден в {LAB5_DIR} или {PROJECT_ROOT}")

ENV_PATH = find_env()
load_dotenv(ENV_PATH, override=True, encoding="utf-8-sig")

API_KEY = os.getenv("LLM_API_KEY") or "lm-studio"
BASE_URL = os.getenv("LLM_BASE_URL") or "http://localhost:1234/v1"
MODELS_RAW = os.getenv("LLM_MODELS") or os.getenv("LLM_MODEL") or ""
MODELS = [m.strip() for m in MODELS_RAW.split(",") if m.strip()]

if not MODELS:
    raise ValueError("LLM_MODEL(S) не задан в .env")

client = OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=600)


# ============================================================
# Ресурсы: RAM, CPU, GPU
# ============================================================
def get_ram():
    vm = psutil.virtual_memory()
    return {
        "total_gb": round(vm.total / 1024**3, 1),
        "used_gb": round(vm.used / 1024**3, 2),
        "available_gb": round(vm.available / 1024**3, 2),
        "percent": vm.percent,
    }


def get_gpu():
    """nvidia-smi: util% + VRAM. Возвращает список GPU или None."""
    try:
        result = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3,
        )
        if result.returncode != 0:
            return None
        lines = [l.strip() for l in result.stdout.strip().split("\n") if l.strip()]
        if not lines:
            return None
        gpus = []
        for line in lines:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3:
                continue
            try:
                gpus.append({
                    "util_percent": int(float(parts[0])),
                    "vram_used_mb": int(float(parts[1])),
                    "vram_total_mb": int(float(parts[2])),
                    "vram_used_gb": round(int(float(parts[1])) / 1024, 2),
                })
            except (ValueError, IndexError):
                continue
        return gpus if gpus else None
    except (FileNotFoundError, subprocess.TimeoutExpired, Exception):
        return None


def snapshot_resources():
    """Снимок текущего состояния RAM/CPU/GPU."""
    psutil.cpu_percent(interval=None)
    time.sleep(0.1)
    return {
        "ts": datetime.now().isoformat(),
        "ram": get_ram(),
        "cpu_percent": psutil.cpu_percent(interval=1.0),
        "gpu": get_gpu(),
    }


def monitor_during_generation(func, interval=0.5):
    """Выполняет func() в основном потоке, а в фоне сэмплит ресурсы."""
    stop_event = threading.Event()
    samples = []

    def sampler():
        while not stop_event.is_set():
            samples.append({
                "cpu": psutil.cpu_percent(interval=None),
                "ram_gb": round(psutil.virtual_memory().used / 1024**3, 2),
                "gpu": get_gpu(),
            })
            stop_event.wait(interval)

    t = threading.Thread(target=sampler, daemon=True)
    t.start()
    result = func()
    stop_event.set()
    t.join(timeout=2)

    return result, samples


def aggregate_samples(samples):
    if not samples:
        return {"samples_n": 0}
    cpu = [s["cpu"] for s in samples]
    ram = [s["ram_gb"] for s in samples]
    gpu_u = [s["gpu"][0]["util_percent"] for s in samples if s["gpu"]]
    vram = [s["gpu"][0]["vram_used_gb"] for s in samples if s["gpu"]]
    return {
        "samples_n": len(samples),
        "cpu_percent_avg": round(sum(cpu) / len(cpu), 1),
        "cpu_percent_max": max(cpu),
        "ram_gb_avg": round(sum(ram) / len(ram), 2),
        "ram_gb_max": max(ram),
        "gpu_util_avg": round(sum(gpu_u) / len(gpu_u), 1) if gpu_u else None,
        "gpu_util_max": max(gpu_u) if gpu_u else None,
        "vram_gb_max": max(vram) if vram else None,
    }


# ============================================================
# Вызов модели
# ============================================================
def ask_model(model, prompt, system="", temperature=0.2, max_tokens=None):
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    kwargs = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens

    started = time.perf_counter()
    error = None
    answer = None
    usage = None

    try:
        response = client.chat.completions.create(**kwargs)
        latency = time.perf_counter() - started
        answer = response.choices[0].message.content
        if hasattr(response, "usage") and response.usage:
            usage = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            }
    except Exception as e:
        latency = time.perf_counter() - started
        error = f"{type(e).__name__}: {e}"

    return answer, latency, usage, error


def try_parse_json(text):
    if not text:
        return None
    t = text.strip()
    if t.startswith("```"):
        lines = t.splitlines()
        if len(lines) >= 2 and lines[-1].strip().startswith("```"):
            t = "\n".join(lines[1:-1])
        else:
            t = "\n".join(lines[1:])
    try:
        return json.loads(t)
    except Exception:
        return None


# ============================================================
# Task 1: сведения о модели
# ============================================================
def task1_model_info():
    print("\n=== Task 1: Model info ===")
    models_from_api = []
    try:
        for m in client.models.list().data:
            models_from_api.append(m.id)
            print(f"  id: {m.id}")
    except Exception as e:
        print(f"  /v1/models error: {e}")
    print(f"  BASE_URL: {BASE_URL}")
    print(f"  From .env: {MODELS}")
    return {
        "base_url": BASE_URL,
        "models_from_env": MODELS,
        "models_from_api": models_from_api,
    }


# ============================================================
# Task 3: быстрый ping
# ============================================================
def task3_api_check(model):
    print("\n=== Task 3: API check ===")
    ans, lat, usage, err = ask_model(model, "Ответь одним словом: работает?")
    print(f"  latency={lat:.2f}s, err={err}")
    print(f"  answer={ans[:100] if ans else None}")
    return {
        "latency_s": round(lat, 3),
        "answer": ans,
        "usage": usage,
        "error": err,
    }


# ============================================================
# Task 5: ресурсы (до / после / во время генерации)
# ============================================================
def task5_resources(model):
    print("\n=== Task 5: Resource monitoring ===")

    print("  Snapshot BEFORE (до первого запроса)...")
    before = snapshot_resources()
    print(f"    RAM: {before['ram']['used_gb']} GB ({before['ram']['percent']}%)")
    print(f"    CPU: {before['cpu_percent']}%")
    if before["gpu"]:
        g = before["gpu"][0]
        print(f"    GPU: {g['util_percent']}% / VRAM {g['vram_used_gb']} GB")
    else:
        print("    GPU: нет")

    # Warm-up: здесь модель загружается
    print("  Warm-up request (загрузка модели)...")
    _, lat_w, _, err_w = ask_model(model, "Привет. Ответь одним предложением.")
    print(f"    warm-up latency={lat_w:.2f}s, err={err_w}")

    print("  Snapshot AFTER (модель загружена)...")
    after = snapshot_resources()
    print(f"    RAM: {after['ram']['used_gb']} GB ({after['ram']['percent']}%)")
    print(f"    CPU: {after['cpu_percent']}%")
    if after["gpu"]:
        g = after["gpu"][0]
        print(f"    GPU: {g['util_percent']}% / VRAM {g['vram_used_gb']} GB")

    # Во время генерации: длинный ответ с параллельным сэмплингом
    print("  Generation with concurrent monitoring...")
    prompt = (
        "Напиши подробный список из 10 методов защиты от фишинга с пояснениями. "
        "Каждый пункт — не менее 2 предложений."
    )
    (ans, lat, usage, err), samples = monitor_during_generation(
        lambda: ask_model(model, prompt, max_tokens=800),
        interval=0.5,
    )
    during = aggregate_samples(samples)

    print(f"  During: {during}")
    print(f"  Generation: latency={lat:.2f}s, tokens={usage['completion_tokens'] if usage else None}, err={err}")

    return {
        "before": before,
        "after": after,
        "during": during,
        "warmup_latency_s": round(lat_w, 3),
        "generation_latency_s": round(lat, 3),
        "generation_tokens": usage["completion_tokens"] if usage else None,
        "generation_error": err,
    }


# ============================================================
# Task 2: 5 тестовых запросов
# ============================================================
def task2_five_queries(model):
    print("\n=== Task 2: 5 test queries ===")
    queries = [
        ("factological",
         "Объясни в 5 предложениях разницу между хэшированием и шифрованием."),
        ("summarization",
         "Суммаризируй следующий текст в 3 пунктах:\n\n"
         "Межсетевой экран (firewall) — это устройство или программа, которая "
         "контролирует входящий и исходящий сетевой трафик на основе заранее "
         "заданных правил. Современные firewalls могут работать на сетевом, "
         "транспортном и прикладном уровнях модели OSI. Правила обычно "
         "описывают разрешённые или запрещённые адреса, порты и протоколы. "
         "Межсетевые экраны часто используются в сочетании с IDS/IPS и "
         "системами обнаружения вторжений."),
        ("classification",
         "Определи категорию события: «пять неуспешных входов, затем успешный "
         "вход с нового IP». Ответ: норма / подозрительно / инцидент и краткое "
         "объяснение."),
        ("structured",
         "Верни JSON с полями risk_level, reason, recommended_action для "
         "события: «пять неуспешных входов, затем успешный вход с нового IP». "
         "JSON должен быть валидным, без markdown-обёрток."),
        ("code",
         "Напиши функцию Python, которая проверяет, содержит ли строка "
         "IPv4-адрес. Приведи только код функции."),
    ]
    results = []
    for qid, prompt in queries:
        print(f"  [{qid}] ...", end=" ", flush=True)
        ans, lat, usage, err = ask_model(model, prompt)
        parsed = try_parse_json(ans) if qid == "structured" else None
        print(f"{lat:.2f}s err={err}" + (f" json_ok={parsed is not None}" if qid == "structured" else ""))
        results.append({
            "id": qid,
            "prompt": prompt,
            "answer": ans,
            "parsed_json": parsed,
            "latency_s": round(lat, 3),
            "usage": usage,
            "error": err,
        })
    return results


# ============================================================
# Task 4: benchmark (6 прогонов, первый отдельно)
# ============================================================
def task4_benchmark(model, n_runs=6):
    print(f"\n=== Task 4: Benchmark ({n_runs} runs) ===")
    prompt = (
        "Объясни принцип наименьших привилегий в информационной безопасности. "
        "Ответь 3-4 предложениями."
    )
    rows = []
    for i in range(1, n_runs + 1):
        ans, lat, usage, err = ask_model(model, prompt)
        out_tokens = usage["completion_tokens"] if usage else None
        speed = round(out_tokens / lat, 2) if out_tokens and lat > 0 else None
        run_type = "первый (включает загрузку)" if i == 1 else "повторный"
        row = {
            "n": i,
            "run_type": run_type,
            "latency_s": round(lat, 3),
            "output_tokens": out_tokens,
            "tokens_per_s": speed,
            "error": err,
        }
        rows.append(row)
        print(f"  [{i}] {run_type}: {lat:.2f}s, tokens={out_tokens}, speed={speed} tok/s")

    # среднее по повторным
    repeats = [r for r in rows if r["n"] > 1]
    if repeats:
        avg = sum(r["latency_s"] for r in repeats) / len(repeats)
        avg_speed = sum(r["tokens_per_s"] for r in repeats if r["tokens_per_s"]) / len(repeats)
        print(f"  Avg (repeats): {avg:.2f}s, {avg_speed:.2f} tok/s")
    return rows


# ============================================================
# Task 6: температура (3 значения × 2 повтора)
# ============================================================
def task6_temperature(model):
    print("\n=== Task 6: Temperature ===")
    prompt = (
        "Предложи пять названий для сервиса автоматического анализа журналов "
        "событий информационной безопасности. Для каждого названия дай "
        "пояснение в одном предложении."
    )
    temps = [0.0, 0.5, 1.0]
    n_repeats = 2
    results = {}
    for t in temps:
        results[t] = []
        print(f"  T={t}:")
        for r in range(1, n_repeats + 1):
            ans, lat, usage, err = ask_model(model, prompt, temperature=t)
            print(f"    [{r}] {lat:.2f}s, len={len(ans) if ans else 0}")
            results[t].append({
                "answer": ans,
                "latency_s": round(lat, 3),
                "usage": usage,
                "error": err,
            })
    return {str(k): v for k, v in results.items()}


# ============================================================
# Task 7: сравнение двух моделей
# ============================================================
def task7_compare(models_list):
    print("\n=== Task 7: Compare models ===")
    if len(models_list) < 2:
        print("  Только одна модель — сравнение пропущено.")
        return None

    model_a, model_b = models_list[0], models_list[1]
    prompt = "Объясни, что такое атака типа SQL-инъекция, в 3 предложениях."
    out = {}
    for name, m in [("A", model_a), ("B", model_b)]:
        ans, lat, usage, err = ask_model(m, prompt)
        speed = round(usage["completion_tokens"] / lat, 2) if usage and lat > 0 else None
        out[name] = {
            "model": m,
            "answer": ans,
            "latency_s": round(lat, 3),
            "usage": usage,
            "tokens_per_s": speed,
            "error": err,
        }
        print(f"  {name} ({m}): {lat:.2f}s, {speed} tok/s")
    return out


# ============================================================
# Task 8: индивидуальное задание
# ============================================================
def task8_individual(model):
    print("\n=== Task 8: Individual — local incident classifier ===")
    system = (
        "Ты аналитик центра мониторинга ИБ. Классифицируй событие как "
        "normal или suspicious. Верни строго один JSON без markdown: "
        '{"label": "normal|suspicious", "risk": "low|medium|high|critical", '
        '"reason": "кратко"}.'
    )
    events = [
        "Пользователь дважды ввёл неверный пароль с рабочего IP, затем успешно вошёл.",
        "25 неудачных попыток входа в admin с IP 185.220.101.42, затем успешный вход.",
        "Плановый бэкап в 02:00 на внутреннее хранилище 10.0.1.15.",
        "Сервисная учётная запись backup запустила python3, обращающийся к /etc/shadow.",
    ]
    results = []
    for i, ev in enumerate(events, 1):
        ans, lat, usage, err = ask_model(model, f"Событие:\n{ev}", system=system, temperature=0.0)
        parsed = try_parse_json(ans)
        print(f"  [{i}] label={parsed.get('label') if parsed else None}, "
              f"risk={parsed.get('risk') if parsed else None}, "
              f"lat={lat:.2f}s, err={err}")
        results.append({
            "n": i,
            "event": ev,
            "answer": ans,
            "parsed": parsed,
            "latency_s": round(lat, 3),
            "error": err,
        })
    return results


# ============================================================
# Сохранение
# ============================================================
def save_all(all_results):
    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2, default=str)
    print(f"\nСохранено: {RESULTS_JSON}")


def save_resources(results):
    with open(RESOURCES_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=str)
    print(f"Сохранено: {RESOURCES_JSON}")


def save_benchmark(rows):
    if not rows:
        return
    with open(BENCHMARK_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Сохранено: {BENCHMARK_CSV}")


def save_examples(task2, task8, model):
    lines = [f"# Примеры ответов — `{model}`\n"]
    lines.append("\n## Task 2: 5 тестовых запросов\n")
    for r in task2:
        lines.append(f"\n### {r['id']}\n")
        lines.append(f"**Prompt:**\n\n```\n{r['prompt']}\n```\n")
        lines.append(f"\n**Answer:**\n\n```\n{r['answer'] or '(пусто)'}\n```\n")
        lines.append(f"\n**Latency:** {r['latency_s']} s | **Usage:** {r['usage']}\n")
    lines.append("\n## Task 8: Индивидуальное задание — классификатор событий ИБ\n")
    for r in task8:
        lines.append(f"\n### Событие {r['n']}\n")
        lines.append(f"**Event:** {r['event']}\n")
        lines.append(f"\n**Answer:**\n\n```\n{r['answer'] or '(пусто)'}\n```\n")
        if r["parsed"]:
            lines.append(f"\n**Parsed:** `{r['parsed']}`\n")
    EXAMPLES_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Сохранено: {EXAMPLES_MD}")


def save_temperature(task6):
    lines = ["# Влияние температуры на творческий запрос\n"]
    labels = {"0.0": "низкая (0.0)", "0.5": "средняя (0.5)", "1.0": "высокая (1.0)"}
    for t, runs in task6.items():
        lines.append(f"\n## {labels.get(t, t)}\n")
        for i, r in enumerate(runs, 1):
            lines.append(f"\n### Повтор {i} (latency={r['latency_s']}s)\n")
            lines.append(f"```\n{r['answer']}\n```\n")
    TEMP_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Сохранено: {TEMP_MD}")


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("Lab 5: Local LLM investigation")
    print("=" * 60)
    print(f"ENV:       {ENV_PATH}")
    print(f"BASE_URL:  {BASE_URL}")
    print(f"Models:    {MODELS}")
    print(f"Result:    {RESULT_DIR}")
    print()
    print("ВНИМАНИЕ: для чистого замера 'до загрузки' перезапустите LM Studio")
    print("          перед запуском скрипта (или выгрузите модель вручную).")
    print()

    primary = MODELS[0]

    all_results = {
        "timestamp": datetime.now().isoformat(),
        "base_url": BASE_URL,
        "models_from_env": MODELS,
    }

    # 1. Информация о модели
    all_results["task1"] = task1_model_info()

    # 5. Ресурсы — ДО любых inference-вызовов
    all_results["task5"] = task5_resources(primary)
    save_resources(all_results["task5"])

    # 3. Ping
    all_results["task3"] = task3_api_check(primary)

    # 2. 5 тестовых запросов
    all_results["task2"] = task2_five_queries(primary)

    # 4. Benchmark
    all_results["task4"] = task4_benchmark(primary, n_runs=6)
    save_benchmark(all_results["task4"])

    # 6. Temperature
    all_results["task6"] = task6_temperature(primary)
    save_temperature(all_results["task6"])

    # 7. Сравнение двух моделей
    all_results["task7"] = task7_compare(MODELS)

    # 8. Индивидуальное задание
    all_results["task8"] = task8_individual(primary)

    # Сохранение
    save_all(all_results)
    save_examples(all_results["task2"], all_results["task8"], primary)

    print("\n=== DONE ===")
    print(f"  {RESULTS_JSON}")
    print(f"  {RESOURCES_JSON}")
    print(f"  {BENCHMARK_CSV}")
    print(f"  {EXAMPLES_MD}")
    print(f"  {TEMP_MD}")