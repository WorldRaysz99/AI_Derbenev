import os
import json
import csv
import time
from pathlib import Path
from datetime import datetime

from dotenv import load_dotenv
from openai import OpenAI

# ---------- Пути ----------
LAB_DIR = Path(__file__).resolve().parent          # ...\Lab1
ROOT_DIR = LAB_DIR.parent                          # ...\AI_Derbenew
RESULT_DIR = LAB_DIR / "result"
RESULT_DIR.mkdir(exist_ok=True)

# ---------- Загрузка .env из корня ----------
load_dotenv(ROOT_DIR / ".env")

API_KEY = os.getenv("LLM_API_KEY")
BASE_URL = os.getenv("LLM_BASE_URL")
MODELS = [m.strip() for m in os.getenv("LLM_MODELS", "").split(",") if m.strip()]
SYSTEM_PROMPT = os.getenv(
    "LLM_SYSTEM_PROMPT",
    "Отвечай точно и по существу. Если задан формат — строго соблюдай его.",
)

if not API_KEY or not BASE_URL or len(MODELS) < 2:
    raise SystemExit(
        f"Проверьте {ROOT_DIR / '.env'}: нужны LLM_API_KEY, LLM_BASE_URL "
        "и минимум две модели в LLM_MODELS через запятую."
    )

# ---------- 10 запросов разных типов ----------
PROMPTS = [
    # 1. Объяснение
    "Объясни студенту 4 курса разницу между хешированием и симметричным шифрованием. Не более 120 слов.",
    # 2. Классификация
    "Определи тип события: «После 15 неудачных попыток входа с одного IP выполнен успешный вход администратора». Выбери: норма / подозрительно / критично и объясни.",
    # 3. Суммаризация
    "Сожми следующий текст до 5 тезисов: «Инцидент произошёл в 03:15 UTC. Атакующий использовал украденные учётные данные. Доступ к серверу БД был получен через VPN. Обнаружено скачивание 2 ГБ данных. Служба ИБ заблокировала сессию через 12 минут».",
    # 4. Структурирование
    "Извлеки сущности из текста и верни JSON с полями: ip, user, timestamp, event_type. Текст: «2026-02-14T03:15:00Z user=admin ip=10.0.0.5 event_type=login_success». Верни только JSON, без пояснений.",
    # 5. Код
    "Напиши Python-функцию проверки SHA-256 строки. Функция должна принимать строку и возвращать hex-дайджест.",
    # 6. Отладка
    "Найди ошибку в коде и исправь её:\n```python\ndef hash_password(pwd):\n    return hashlib.sha256(pwd).hexdigest()\n```",
    # 7. Аналитика
    "Предложи план первичного анализа подозрительного входа в корпоративную систему. Перечисли шаги.",
    # 8. ИБ
    "Назови 5 рисков использования внешней LLM для анализа внутренних документов организации.",
    # 9. Деловой текст
    "Сформулируй краткое уведомление сотрудникам о запрете передачи паролей в AI-сервисы. Тон — официальный.",
    # 10. Жёсткий формат
    "Ответ только таблицей Markdown: риск | вероятность | ущерб | мера защиты. Оцени 4 риска AI-агента с доступом к почте. Никакого текста до и после таблицы.",
]

# ---------- Клиент ----------
client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

def ask_model(model: str, prompt: str):
    started = time.perf_counter()
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
        )
        elapsed = time.perf_counter() - started
        return response.choices[0].message.content, round(elapsed, 3), None
    except Exception as exc:
        elapsed = time.perf_counter() - started
        return None, round(elapsed, 3), str(exc)

# ---------- Эксперимент ----------
results = []
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
experiment_date = datetime.now().strftime("%Y-%m-%d")

for model in MODELS:
    print(f"\n=== Модель: {model} ===")
    for i, prompt in enumerate(PROMPTS, start=1):
        print(f"  [{i:02d}] отправка...", end=" ", flush=True)
        answer, latency, error = ask_model(model, prompt)
        results.append({
            "date": experiment_date,
            "model": model,
            "prompt_id": i,
            "prompt": prompt,
            "latency_sec": latency,
            "answer": answer,
            "error": error,
        })
        print(f"ERROR: {error[:80]}" if error else f"OK ({latency} c)")

# ---------- Сохранение в Lab1/result ----------
json_path = RESULT_DIR / f"results_Lab1_{timestamp}.json"
with json_path.open("w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

csv_path = RESULT_DIR / f"results_Lab1_{timestamp}.csv"
with csv_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["date", "model", "prompt_id", "prompt", "latency_sec", "answer", "error"],
    )
    writer.writeheader()
    writer.writerows(results)

print(f"\nГотово. Сохранено:")
print(f"  JSON: {json_path}")
print(f"  CSV : {csv_path}")
print(f"  Всего записей: {len(results)}")