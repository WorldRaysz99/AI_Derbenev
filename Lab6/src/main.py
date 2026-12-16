import os
import re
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
LAB6_DIR = SCRIPT_DIR.parent
PROJECT_ROOT = LAB6_DIR.parent

RESULT_DIR = LAB6_DIR / "result"
RESULT_DIR.mkdir(parents=True, exist_ok=True)
TESTS_PATH = LAB6_DIR / "data" / "test_cases.json"

RAW_CSV = RESULT_DIR / "raw_results.csv"
RAW_JSON = RESULT_DIR / "raw_results.json"
SUMMARY_JSON = RESULT_DIR / "summary.json"
COST_JSON = RESULT_DIR / "cost.json"
LOCAL_RES_JSON = RESULT_DIR / "local_resources.json"
EXAMPLES_MD = RESULT_DIR / "examples.md"


# ---------- .env ----------
def find_env():
    for p in [LAB6_DIR / ".env", PROJECT_ROOT / ".env"]:
        if p.is_file():
            return p
    raise FileNotFoundError(".env не найден")


ENV_PATH = find_env()
load_dotenv(ENV_PATH, override=True, encoding="utf-8-sig")

LOCAL_BASE = os.getenv("LOCAL_BASE_URL", "http://localhost:1234/v1")
LOCAL_KEY = os.getenv("LOCAL_API_KEY", "lm-studio")
LOCAL_MODEL = os.getenv("LOCAL_MODEL", "google/gemma-4-26b-a4b-qat")

CLOUD_BASE = os.getenv("CLOUD_BASE_URL", "")
CLOUD_KEY = os.getenv("CLOUD_API_KEY", "")
CLOUD_MODEL = os.getenv("CLOUD_MODEL", "")

PRICE_IN = float(os.getenv("CLOUD_PRICE_INPUT_PER_M", "0") or "0")
PRICE_OUT = float(os.getenv("CLOUD_PRICE_OUTPUT_PER_M", "0") or "0")

import uuid
import warnings
import requests
import httpx

warnings.filterwarnings("ignore")

local_client = OpenAI(api_key=LOCAL_KEY, base_url=LOCAL_BASE, timeout=600)


def _make_gigachat_client():
    """OAuth-токен для GigaChat + OpenAI-клиент с verify=False."""
    auth_key = os.getenv("GIGACHAT_AUTH_KEY", "")
    scope = os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS")
    if not auth_key:
        print("⚠ GIGACHAT_AUTH_KEY не задан — пропускаю облако")
        return None
    try:
        r = requests.post(
            "https://ngw.devices.sberbank.ru:9443/api/v2/oauth",
            headers={
                "Authorization": f"Basic {auth_key}",
                "RqUID": str(uuid.uuid4()),
                "Content-Type": "application/x-www-form-urlencoded",
                "Accept": "application/json",
            },
            data={"scope": scope},
            verify=False,
            timeout=30,
        )
        r.raise_for_status()
        token = r.json()["access_token"]
        print(f"GigaChat OAuth OK, token {token[:12]}…")
        return OpenAI(
            api_key=token,
            base_url=os.getenv("CLOUD_BASE_URL",
                               "https://gigachat.devices.sberbank.ru/api/v1"),
            http_client=httpx.Client(verify=False, timeout=120),
        )
    except Exception as e:
        print(f"⚠ GigaChat OAuth failed: {type(e).__name__}: {e}")
        return None


if os.getenv("CLOUD_PROVIDER", "").lower() == "gigachat":
    CLOUD_MODEL = os.getenv("GIGACHAT_MODEL", "GigaChat")
    cloud_client = _make_gigachat_client()
else:
    cloud_client = (
        OpenAI(api_key=CLOUD_KEY, base_url=CLOUD_BASE, timeout=120)
        if CLOUD_BASE and CLOUD_KEY and CLOUD_MODEL else None
    )

SYSTEM_PROMPT = "Отвечай точно и структурированно. Не выдумывай факты."


# ---------- Ресурсы ----------
def get_ram():
    vm = psutil.virtual_memory()
    return {"used_gb": round(vm.used / 1024**3, 2),
            "total_gb": round(vm.total / 1024**3, 1),
            "percent": vm.percent}


def get_gpu():
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3,
        )
        if r.returncode != 0:
            return None
        lines = [l for l in r.stdout.strip().split("\n") if l.strip()]
        out = []
        for line in lines:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                out.append({
                    "util_percent": int(float(parts[0])),
                    "vram_used_gb": round(int(float(parts[1])) / 1024, 2),
                    "vram_total_gb": round(int(float(parts[2])) / 1024, 2),
                })
        return out if out else None
    except Exception:
        return None


def snapshot_resources():
    return {
        "ts": datetime.now().isoformat(),
        "ram": get_ram(),
        "cpu_percent": psutil.cpu_percent(interval=1.0),
        "gpu": get_gpu(),
    }


def monitor_during_generation(func, interval=0.5):
    stop = threading.Event()
    samples = []

    def sampler():
        while not stop.is_set():
            samples.append({
                "cpu": psutil.cpu_percent(interval=None),
                "ram_gb": round(psutil.virtual_memory().used / 1024**3, 2),
                "gpu": get_gpu(),
            })
            stop.wait(interval)

    t = threading.Thread(target=sampler, daemon=True)
    t.start()
    result = func()
    stop.set()
    t.join(timeout=2)

    if not samples:
        return result, {"samples_n": 0}
    cpu = [s["cpu"] for s in samples]
    ram = [s["ram_gb"] for s in samples]
    gpu_u = [s["gpu"][0]["util_percent"] for s in samples if s["gpu"]]
    vram = [s["gpu"][0]["vram_used_gb"] for s in samples if s["gpu"]]
    return result, {
        "samples_n": len(samples),
        "cpu_avg": round(sum(cpu) / len(cpu), 1),
        "cpu_max": max(cpu),
        "ram_avg_gb": round(sum(ram) / len(ram), 2),
        "ram_max_gb": max(ram),
        "gpu_avg": round(sum(gpu_u) / len(gpu_u), 1) if gpu_u else None,
        "gpu_max": max(gpu_u) if gpu_u else None,
        "vram_max_gb": max(vram) if vram else None,
    }


# ---------- Вызов ----------
def ask(client, model, prompt, system=SYSTEM_PROMPT, temperature=0.2, max_tokens=None):
    """Возвращает answer, latency, ttft, usage, error."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    kwargs = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }
    if max_tokens:
        kwargs["max_tokens"] = max_tokens

    started = time.perf_counter()
    ttft = None
    answer = None
    usage = None
    error = None

    # Пытаемся со стримом, чтобы замерить TTFT
    try:
        stream_kwargs = dict(kwargs)
        stream_kwargs["stream"] = True
        try:
            stream_kwargs["stream_options"] = {"include_usage": True}
        except Exception:
            pass

        chunks = []
        stream = client.chat.completions.create(**stream_kwargs)
        for chunk in stream:
            if ttft is None:
                ttft = time.perf_counter() - started
            if chunk.choices:
                delta = chunk.choices[0].delta
                content = getattr(delta, "content", None)
                if content:
                    chunks.append(content)
            if hasattr(chunk, "usage") and chunk.usage:
                usage = {
                    "prompt_tokens": chunk.usage.prompt_tokens,
                    "completion_tokens": chunk.usage.completion_tokens,
                    "total_tokens": chunk.usage.total_tokens,
                }
        answer = "".join(chunks)
        if not answer:
            raise RuntimeError("empty streaming response")
    except Exception:
        # fallback — обычный (не-стрим) вызов
        ttft = None
        try:
            resp = client.chat.completions.create(**kwargs)
            answer = resp.choices[0].message.content
            if hasattr(resp, "usage") and resp.usage:
                usage = {
                    "prompt_tokens": resp.usage.prompt_tokens,
                    "completion_tokens": resp.usage.completion_tokens,
                    "total_tokens": resp.usage.total_tokens,
                }
        except Exception as e:
            error = f"{type(e).__name__}: {e}"

    latency = time.perf_counter() - started
    return {
        "answer": answer,
        "latency_s": round(latency, 3),
        "ttft_s": round(ttft, 3) if ttft else None,
        "usage": usage,
        "error": error,
    }


# ---------- Парсинг JSON ----------
def parse_json(text):
    if not text:
        return None
    t = text.strip()
    if t.startswith("```"):
        lines = t.splitlines()
        t = "\n".join(lines[1:-1]) if lines[-1].strip().startswith("```") else "\n".join(lines[1:])
    try:
        return json.loads(t)
    except Exception:
        # ищем последний { ... }
        m = re.search(r"\{.*\}", t, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return None
        return None


# ---------- Оценка ----------
def score_exact_match(answer, expected):
    if not answer:
        return 0
    norm = answer.strip().lower()
    return 2 if expected.lower() in norm else 0


def score_json_fields(answer, expected_json):
    parsed = parse_json(answer)
    if not parsed:
        return 0, None
    total = len(expected_json)
    correct = 0
    for k, v in expected_json.items():
        if k not in parsed:
            continue
        if v is None:
            if parsed[k] in (None, "", "unknown", "N/A"):
                correct += 1
        elif str(parsed[k]).lower() == str(v).lower():
            correct += 1
    return round(2 * correct / total, 2), parsed


def score_code_substring(answer, expected_substring):
    if not answer:
        return 0
    return 2 if expected_substring.lower() in answer.lower() else 0


def score_contains(answer, expected):
    if not answer:
        return 0
    return 2 if expected.lower() in answer.lower() else 0


def score_answer(test, answer):
    """Возвращает (score, parsed, note). score=None — ручная оценка."""
    criterion = test.get("criterion", "")
    if criterion == "exact_match":
        return score_exact_match(answer, test.get("expected", "")), None, ""
    if criterion == "json_fields":
        s, parsed = score_json_fields(answer, test.get("expected_json", {}))
        return s, parsed, ""
    if criterion == "code_substring":
        return score_code_substring(answer, test.get("expected_substring", "")), None, ""
    if criterion == "contains":
        return score_contains(answer, test.get("expected", "")), None, ""
    if criterion == "rubric":
        return None, None, "manual"
    return None, None, "unknown criterion"


# ---------- Прогон ----------
def run_model(provider_name, client, model, tests):
    print(f"\n=== Provider: {provider_name} ({model}) ===")
    rows = []

    # До запуска — снимок локальных ресурсов (для локальной модели)
    if provider_name == "local":
        print("  Snapshot BEFORE...")
        before = snapshot_resources()
        ask(client, model, "Привет. Ответь одним предложением.")
        print("  Snapshot AFTER warm-up...")
        after = snapshot_resources()
        local_resources["before"] = before
        local_resources["after"] = after

    for i, test in enumerate(tests, 1):
        repeats = int(test.get("repeats", 1))
        for r in range(1, repeats + 1):
            print(f"  [{i}/{len(tests)}] {test['id']} (repeat {r}/{repeats})...",
                  end=" ", flush=True)

            def _do():
                return ask(client, model, test["prompt"])

            if provider_name == "local" and r == 1 and test["id"] == "T01":
                res, during = monitor_during_generation(_do, interval=0.5)
                local_resources["during"] = during
            else:
                res = _do()

            score, parsed, note = score_answer(test, res["answer"])

            row = {
                "timestamp": datetime.now().isoformat(),
                "provider": provider_name,
                "model": model,
                "test_id": test["id"],
                "type": test["type"],
                "repeat": r,
                "latency_s": res["latency_s"],
                "ttft_s": res["ttft_s"],
                "prompt_tokens": res["usage"]["prompt_tokens"] if res["usage"] else None,
                "completion_tokens": res["usage"]["completion_tokens"] if res["usage"] else None,
                "score": score,
                "score_note": note,
                "error": res["error"],
                "prompt": test["prompt"],
                "answer": res["answer"],
            }
            rows.append(row)

            flag = "OK" if not res["error"] else "ERR"
            sc = score if score is not None else "manual"
            print(f"{res['latency_s']:.2f}s, score={sc}, {flag}")

    return rows


# ---------- Сводка ----------
def summarize(rows):
    out = {}
    for provider in ["local", "cloud"]:
        prov_rows = [r for r in rows if r["provider"] == provider]
        if not prov_rows:
            continue
        lat = [r["latency_s"] for r in prov_rows if not r["error"]]
        ttft = [r["ttft_s"] for r in prov_rows if r["ttft_s"] is not None]
        scores = [r["score"] for r in prov_rows if r["score"] is not None]
        errors = sum(1 for r in prov_rows if r["error"])
        in_tok = sum(r["prompt_tokens"] or 0 for r in prov_rows)
        out_tok = sum(r["completion_tokens"] or 0 for r in prov_rows)
        out[provider] = {
            "n_runs": len(prov_rows),
            "errors": errors,
            "avg_latency_s": round(sum(lat) / len(lat), 3) if lat else None,
            "median_latency_s": round(sorted(lat)[len(lat)//2], 3) if lat else None,
            "avg_ttft_s": round(sum(ttft) / len(ttft), 3) if ttft else None,
            "avg_score": round(sum(scores) / len(scores), 2) if scores else None,
            "score_distribution": {
                "0": sum(1 for s in scores if s == 0),
                "1": sum(1 for s in scores if s == 1),
                "2": sum(1 for s in scores if s == 2),
                "manual": sum(1 for r in prov_rows if r["score"] is None),
            },
            "total_input_tokens": in_tok,
            "total_output_tokens": out_tok,
        }
    return out


def compute_cost(rows):
    cloud_rows = [r for r in rows if r["provider"] == "cloud" and not r["error"]]
    if not cloud_rows:
        return None
    in_tok = sum(r["prompt_tokens"] or 0 for r in cloud_rows)
    out_tok = sum(r["completion_tokens"] or 0 for r in cloud_rows)
    total = in_tok + out_tok
    cost_test = (in_tok / 1_000_000) * PRICE_IN + (out_tok / 1_000_000) * PRICE_OUT
    avg_per_req = cost_test / len(cloud_rows) if cloud_rows else 0
    return {
        "n_requests": len(cloud_rows),
        "total_input_tokens": in_tok,
        "total_output_tokens": out_tok,
        "total_tokens": total,
        "price_input_per_M": PRICE_IN,
        "price_output_per_M": PRICE_OUT,
        "cost_test_set_usd": round(cost_test, 6),
        "cost_per_request_usd": round(avg_per_req, 8),
        "cost_1000_requests_usd": round(avg_per_req * 1000, 4),
        "cost_100000_requests_usd": round(avg_per_req * 100000, 2),
        "date": datetime.now().isoformat(),
    }


# ---------- Сохранение ----------
def save_csv(rows):
    if not rows:
        return
    with open(RAW_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)


def save_examples(rows, tests):
    lines = ["# Примеры ответов\n"]
    seen = set()
    for r in rows:
        key = (r["test_id"], r["provider"], r["repeat"])
        if key in seen:
            continue
        seen.add(key)
        lines.append(f"\n## {r['test_id']} / {r['provider']} / repeat {r['repeat']}\n")
        lines.append(f"**Score:** {r['score'] if r['score'] is not None else 'manual'}\n")
        lines.append(f"**Latency:** {r['latency_s']}s, TTFT: {r['ttft_s']}s\n")
        lines.append(f"\n**Answer:**\n\n```\n{r['answer'] or '(пусто)'}\n```\n")
    EXAMPLES_MD.write_text("\n".join(lines), encoding="utf-8")


# ---------- Main ----------
if __name__ == "__main__":
    print("=" * 60)
    print("Lab 6: Local vs Cloud LLM comparison")
    print("=" * 60)
    print(f"ENV:        {ENV_PATH}")
    print(f"Local:      {LOCAL_BASE} / {LOCAL_MODEL}")
    print(f"Cloud:      {CLOUD_BASE} / {CLOUD_MODEL}")
    print(f"Prices:     ${PRICE_IN}/1M in, ${PRICE_OUT}/1M out")
    print(f"Tests:      {TESTS_PATH}")
    print(f"Result:     {RESULT_DIR}")
    print()

    if not CLOUD_BASE or not CLOUD_KEY or not CLOUD_MODEL:
        print("⚠ CLOUD_* не заданы — будет только локальный прогон.")
        print("  Заполните CLOUD_BASE_URL / CLOUD_API_KEY / CLOUD_MODEL в .env")
        print()

    tests = json.loads(TESTS_PATH.read_text(encoding="utf-8"))["tests"]
    print(f"Loaded {len(tests)} tests")

    local_resources = {}
    all_rows = []

    # Local
    print("\n>>> LOCAL RUN <<<")
    local_rows = run_model("local", local_client, LOCAL_MODEL, tests)
    all_rows.extend(local_rows)

    # Cloud
    if cloud_client is not None:
        print("\n>>> CLOUD RUN <<<")
        cloud_rows = run_model("cloud", cloud_client, CLOUD_MODEL, tests)
        all_rows.extend(cloud_rows)

    # Save
    save_csv(all_rows)
    save_json(all_rows, RAW_JSON)
    save_json(local_resources, LOCAL_RES_JSON)

    summary = summarize(all_rows)
    save_json(summary, SUMMARY_JSON)

    cost = compute_cost(all_rows)
    if cost:
        save_json(cost, COST_JSON)

    save_examples(all_rows, tests)

    print("\n=== SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if cost:
        print("\n=== COST (cloud) ===")
        print(json.dumps(cost, ensure_ascii=False, indent=2))

    print("\nСохранено:")
    for p in [RAW_CSV, RAW_JSON, SUMMARY_JSON, COST_JSON, LOCAL_RES_JSON, EXAMPLES_MD]:
        if p.exists():
            print(f"  {p}")