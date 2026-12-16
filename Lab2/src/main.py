import os
import time
import json
import csv
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv
from openai import OpenAI

# ---------- Пути ----------
# main.py лежит в AI_Derbenev/Lab2/src/
# .env лежит в AI_Derbenev/Lab2/
# результаты — в AI_Derbenev/Lab2/result/
SCRIPT_DIR = Path(__file__).resolve().parent          # .../Lab2/src
LAB2_DIR = SCRIPT_DIR.parent                          # .../Lab2
PROJECT_ROOT = LAB2_DIR.parent                        # .../AI_Derbenev

ENV_PATH = LAB2_DIR / ".env"
RESULT_DIR = LAB2_DIR / "result"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_CSV = RESULT_DIR / "results.csv"
RESULTS_JSON = RESULT_DIR / "results.json"

if not ENV_PATH.is_file():
    raise FileNotFoundError(
        f".env не найден. Ожидался по пути: {ENV_PATH}"
    )

# override=True — значения из .env важнее системных/PyCharm Run Configuration
# utf-8-sig — корректно читает файлы с BOM из Блокнота Windows
load_dotenv(ENV_PATH, override=True, encoding="utf-8-sig")

# Поддержка обоих имён на случай опечатки LLM_MODELS
API_KEY  = os.getenv("LLM_API_KEY")  or os.getenv("API_KEY")
BASE_URL = os.getenv("LLM_BASE_URL") or os.getenv("BASE_URL")
MODEL    = os.getenv("LLM_MODEL")    or os.getenv("LLM_MODELS")

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

# ---------- Базовая функция вызова ----------
def ask_model(prompt: str, system: str = "", temperature=None, max_tokens=None):
    kwargs = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
    }
    if temperature is not None:
        kwargs["temperature"] = temperature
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
        error = str(e)
    return answer, latency, usage, error


# ---------- Сохранение результатов ----------
def save_result(record: dict):
    file_exists = RESULTS_CSV.is_file()
    with open(RESULTS_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "timestamp", "model", "experiment", "temperature", "max_tokens",
            "system_id", "repeat", "latency_s", "answer", "error",
            "prompt_tokens", "completion_tokens", "total_tokens"
        ])
        if not file_exists:
            writer.writeheader()
        writer.writerow(record)

    data = []
    if RESULTS_JSON.is_file():
        with open(RESULTS_JSON, "r", encoding="utf-8") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                data = []
    data.append(record)
    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def make_record(experiment, system_id, repeat, answer, latency, usage, error,
                temperature=None, max_tokens=None):
    return {
        "timestamp": datetime.now().isoformat(),
        "model": MODEL,
        "experiment": experiment,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "system_id": system_id,
        "repeat": repeat,
        "latency_s": round(latency, 4),
        "answer": answer,
        "error": error,
        "prompt_tokens": usage["prompt_tokens"] if usage else None,
        "completion_tokens": usage["completion_tokens"] if usage else None,
        "total_tokens": usage["total_tokens"] if usage else None,
    }


# ---------- Этап 1 ----------
def stage1_baseline():
    print("=== Этап 1: базовая конфигурация ===")
    prompts = [
        "Что такое информационная безопасность? Ответь кратко.",
        "Перечисли три основных принципа ИБ.",
        "Объясни, что такое фишинг, одним предложением.",
    ]
    for i, prompt in enumerate(prompts, 1):
        ans, lat, usage, err = ask_model(prompt, system="")
        rec = make_record("baseline", "sys_default", i, ans, lat, usage, err)
        save_result(rec)
        print(f"[{i}] latency={lat:.2f}s error={err}")


# ---------- Этап 2 ----------
def stage2_system_prompt():
    print("=== Этап 2: system prompt ===")
    user_prompt = (
        "Событие: в 03:17 зафиксировано 25 неудачных попыток входа в учётную "
        "запись admin с одного IP, после чего произошёл успешный вход. "
        "Проанализируй ситуацию."
    )
    systems = {
        "sys_01": "Отвечай на запрос пользователя.",
        "sys_02": (
            "Ты ассистент аналитика ИБ. Отвечай не более чем в 5 пунктах. "
            "Для каждого пункта укажи риск и рекомендуемое действие."
        ),
        "sys_03": (
            "Ты ассистент аналитика ИБ. Не выдумывай недостающие данные. "
            "Явно отделяй факты от предположений. Ответ верни в формате: "
            "Факты / Гипотезы / Действия."
        ),
    }
    for sys_id, system in systems.items():
        ans, lat, usage, err = ask_model(user_prompt, system=system)
        rec = make_record("system_prompt", sys_id, 1, ans, lat, usage, err)
        save_result(rec)
        print(f"{sys_id}: latency={lat:.2f}s error={err}")


# ---------- Этап 3 ----------
def stage3_temperature():
    print("=== Этап 3: temperature ===")
    prompt = (
        "Предложи пять названий сервиса для автоматического анализа журналов "
        "событий информационной безопасности. Для каждого названия дай "
        "пояснение в одном предложении."
    )
    temperatures = [0.0, 0.3, 0.7, 1.0]
    repeats = 5
    for temp in temperatures:
        for r in range(1, repeats + 1):
            ans, lat, usage, err = ask_model(prompt, system="", temperature=temp)
            rec = make_record("temperature", "sys_none", r, ans, lat, usage, err,
                              temperature=temp)
            save_result(rec)
            print(f"T={temp} repeat={r} latency={lat:.2f}s error={err}")


# ---------- Этап 4 ----------
def stage4_max_tokens():
    print("=== Этап 4: max_tokens ===")
    prompt = (
        "Объясни студенту 4 курса архитектуру RAG-системы: ingestion, "
        "chunking, embeddings, vector database, retrieval, prompt construction "
        "и generation. Для каждого этапа укажи его назначение и одну типичную "
        "ошибку."
    )
    limits = [100, 400, 1200]
    for limit in limits:
        ans, lat, usage, err = ask_model(prompt, system="", max_tokens=limit)
        rec = make_record("max_tokens", "sys_none", 1, ans, lat, usage, err,
                          max_tokens=limit)
        save_result(rec)
        print(f"max_tokens={limit} latency={lat:.2f}s error={err}")


# ---------- Этап 5 ----------
def stage5_practical_config():
    print("=== Этап 5: практическая конфигурация ===")
    system = (
        "Ты ассистент аналитика ИБ. Отвечай кратко, не более 7 пунктов. "
        "Не выдумывай факты. Если данных недостаточно — укажи это. "
        "Формат ответа: Факты / Гипотезы / Действия."
    )
    user_prompt = (
        "Событие: в 03:17 зафиксировано 25 неудачных попыток входа в учётную "
        "запись admin с одного IP, после чего произошёл успешный вход. "
        "Проанализируй ситуацию."
    )
    ans, lat, usage, err = ask_model(
        user_prompt, system=system, temperature=0.0, max_tokens=500
    )
    rec = make_record("practical_config", "sys_practical", 1, ans, lat, usage, err,
                      temperature=0.0, max_tokens=500)
    save_result(rec)
    print(f"practical: latency={lat:.2f}s error={err}")


if __name__ == "__main__":
    if not ENV_PATH.is_file():
        raise FileNotFoundError(f".env не найден по пути: {ENV_PATH}")
    if not MODEL:
        raise ValueError("LLM_MODEL не задан в .env")

    print(f"Модель:     {MODEL}")
    print(f".env:       {ENV_PATH}")
    print(f"Результаты: {RESULT_DIR}")
    print()

    # Чистый прогон — раскомментируйте, если нужно обнулить старые результаты
    # for p in (RESULTS_CSV, RESULTS_JSON):
    #     if p.is_file():
    #         p.unlink()

    stage1_baseline()
    stage2_system_prompt()
    stage3_temperature()
    stage4_max_tokens()
    stage5_practical_config()

    print("\nГотово. Результаты:")
    print(" ", RESULTS_CSV)
    print(" ", RESULTS_JSON)