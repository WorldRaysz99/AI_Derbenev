# Лабораторная работа №6 — Сравнение локальных и облачных LLM

## Тема и цель

**Тема:** Сравнение локальных и облачных больших языковых моделей: качество, производительность, стоимость и безопасность.

**Цель:** научиться обоснованно выбирать архитектуру применения LLM, сопоставляя качество ответа, задержку, пропускную способность, стоимость, требования к вычислительным ресурсам, приватность данных и эксплуатационные риски.

## Задачи

- Сравнить одну локальную и одну облачную модель на одинаковом наборе заданий.
- Использовать одинаковую системную инструкцию и максимально близкие параметры генерации (`temperature=0.2`, `max_tokens` по умолчанию).
- Выполнить 3 повтора для задач с высокой вариативностью (классификация).
- Автоматически измерять задержку, TTFT, токены.
- Оценить качество: объективные критерии для точных ответов, рубрика 0–2 для открытой генерации.
- Рассчитать стоимость облачной модели на 30 / 1 000 / 100 000 запросов.
- Измерить локальные ресурсы (RAM, CPU, GPU, VRAM).
- Провести анализ ИБ и предложить гибридную архитектуру с правилом маршрутизации.

## Технологии и структура

### Используемые технологии

| Технология | Назначение |
|---|---|
| Python 3.10+ | язык реализации эксперимента |
| `openai` (SDK) | единый клиент для локального и облачного API |
| `python-dotenv` | загрузка настроек из `.env` |
| `psutil` | измерение RAM/CPU |
| `nvidia-smi` (через `subprocess`) | измерение GPU util и VRAM |
| `threading` | фоновый сэмплинг ресурсов во время генерации |
| `requests` | OAuth для GigaChat (получение access_token) |
| `httpx` (`verify=False`) | HTTP-клиент с отключённой проверкой TLS для сертификата Минцифры |
| `pandas` | агрегация и подсчёт метрик |
| LM Studio | локальный сервер инференса (`http://localhost:1234/v1`) |
| `google/gemma-4-26b-a4b-qat` | локальная модель, 26B, QAT |
| GigaChat (Сбер) | облачная модель, OpenAI-совместимый endpoint |

### Структура проекта

```text
Lab6/
├── .env                  # настройки локальной и облачной модели, тарифы
├── .gitignore
├── src/
│   ├── main.py           # стенд: 20 тестов × 2 модели + ресурсы + стоимость
│   └── check_gigachat.py # диагностика OAuth GigaChat (опционально)
├── data/
│   ├── test_cases.json   # 20 заданий, 4 типа, repeats для classification
│   └── make_tests.py     # скрипт-генератор test_cases.json
├── result/
│   ├── raw_results.csv   # 60 строк: 30 локальных + 30 облачных
│   ├── raw_results.json
│   ├── summary.json      # сводка по моделям
│   ├── cost.json         # стоимость облака на 30 / 1000 / 100000
│   ├── local_resources.json # before / after / during
│   └── examples.md       # примеры ответов локальной и облачной
├── README.md
└── requirements.txt
```

## Решение

Эксперимент автоматизирован в `Lab6/src/main.py`.

### Основные элементы реализации

**1. Единый `ask()` для двух провайдеров** — сначала пробует стрим (чтобы замерить TTFT), при ошибке откатывается на non-stream:

```python
def ask(client, model, prompt, system=SYSTEM_PROMPT, temperature=0.2, max_tokens=None):
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    kwargs = {"model": model, "messages": messages, "temperature": temperature}
    if max_tokens:
        kwargs["max_tokens"] = max_tokens

    started = time.perf_counter()
    ttft = None
    try:
        # стрим для замера TTFT
        stream = client.chat.completions.create(**kwargs, stream=True,
                                                 stream_options={"include_usage": True})
        chunks = []
        for chunk in stream:
            if ttft is None:
                ttft = time.perf_counter() - started
            if chunk.choices and chunk.choices[0].delta.content:
                chunks.append(chunk.choices[0].delta.content)
        answer = "".join(chunks)
    except Exception:
        ttft = None
        try:
            resp = client.chat.completions.create(**kwargs)
            answer = resp.choices[0].message.content
            usage = {...}
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
    latency = time.perf_counter() - started
    return {"answer": answer, "latency_s": round(latency, 3),
            "ttft_s": round(ttft, 3) if ttft else None, "usage": usage, "error": error}
```

**2. OAuth для GigaChat** — по `Authorization key` из `.env` получаем `access_token`, живёт 30 минут; `verify=False` — для сертификата Минцифры:

```python
def _make_gigachat_client():
    r = requests.post(
        "https://ngw.devices.sberbank.ru:9443/api/v2/oauth",
        headers={"Authorization": f"Basic {GIGACHAT_AUTH_KEY}",
                 "RqUID": str(uuid.uuid4()),
                 "Content-Type": "application/x-www-form-urlencoded"},
        data={"scope": "GIGACHAT_API_PERS"},
        verify=False, timeout=30,
    )
    token = r.json()["access_token"]
    return OpenAI(api_key=token,
                  base_url="https://gigachat.devices.sberbank.ru/api/v1",
                  http_client=httpx.Client(verify=False, timeout=120))
```

**3. Тестовый набор** — 20 заданий четырёх типов:

| Тип | Задания | Повторы | Критерий успешности |
|---|---|---:|---|
| classification | T01–T05 | 3 | `exact_match` (normal/suspicious в ответе) |
| extraction | T06–T10 | 1 | `json_fields` (доля верных полей из 4) |
| analysis | T11–T15 | 1 | ручная рубрика 0–2 |
| code | T16–T20 | 1 | `code_substring` / `exact_match` / `contains` |

**4. Автооценка** — `score_answer()` для classification/extraction/code; для analysis — `manual`:

```python
def score_json_fields(answer, expected_json):
    parsed = parse_json(answer)
    if not parsed:
        return 0
    correct = sum(
        1 for k, v in expected_json.items()
        if k in parsed and (
            (v is None and parsed[k] in (None, "", "unknown"))
            or str(parsed[k]).lower() == str(v).lower()
        )
    )
    return round(2 * correct / len(expected_json), 2)
```

**5. Сбор локальных ресурсов** — `psutil` + `nvidia-smi` + фоновый `threading` с интервалом 0.5 с (23–46 замеров на генерацию).

**6. Стоимость** — по формуле методички, `cost = in/1M × price_in + out/1M × price_out`, экстраполяция на 1 000 и 100 000 запросов.

## Объяснение принятого решения

- **Единый `openai` SDK** для двух провайдеров — GigaChat и LM Studio оба OpenAI-совместимые, поэтому `ask()` не зависит от провайдера, а меняется только `base_url` и способ аутентификации.
- **GigaChat как облачный провайдер** — потому что OpenRouter и GitHub Models оказались недоступны из РФ (GitHub Models вернул 30/30 `APIConnectionError`), а GigaChat — российский сервис с бесплатным стартовым тарифом и OpenAI-совместимым endpoint.
- **OAuth вместо статического ключа** для GigaChat — это требование Сбера (Authorization key → access_token с TTL 30 минут). Токен живёт достаточно долго для одного прогона (30 вызовов ≈ 10–15 с).
- **`verify=False`** для GigaChat — сертификат Минцифры не всегда установлен на машине студента; в учебной работе это допустимо, в production — нужно ставить сертификат.
- **3 повтора для classification** — этот тип наиболее вариативен (модель может колебаться между normal/suspicious); 3 прогона дают оценку стабильности.
- **Только 1 повтор для extraction/analysis/code** — там ответы однозначны, повтор не добавит информации, а прогон занимает время (локальные 30 вызовов — ~9 минут).
- **Автооценка через `exact_match` + `json_fields` + `code_substring`** — объективна и воспроизводима; analysis оценивается вручную по рубрике 0–2, потому что там нет одного правильного текста.
- **`SYSTEM_PROMPT` одинаков для обеих моделей** — «Отвечай точно и структурированно. Не выдумывай факты.» — исключает разницу из-за системной инструкции.
- **`temperature=0.2` зафиксирована** — низкая, чтобы снизить разброс; одинаковая для обоих провайдеров.
- **Фоновый сэмплинг ресурсов** (threading + 0.5 с) — даёт реалистичные avg/max во время генерации, а не точку в момент запроса.
- **`nvidia-smi` через `subprocess`** — без `pynvml`, меньше зависимостей, работает везде, где есть драйвер.
- **Первый warm-up запрос** — перед снимком «до/после» ресурсов, чтобы модель загрузилась в VRAM (иначе «до» покажет неполные данные).
- **Пути через `Path(__file__)`** — работает из PyCharm и из терминала из любой папки.

## Как запустить проект

Нужны Python 3.10+, работающий LM Studio (`http://localhost:1234/v1`) с загруженной `google/gemma-4-26b-a4b-qat`, и ключ GigaChat.

```text
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**`.env` в `Lab6/`:**

```env
# --- Локальная модель ---
LOCAL_BASE_URL=http://localhost:1234/v1
LOCAL_API_KEY=lm-studio
LOCAL_MODEL=google/gemma-4-26b-a4b-qat

# --- Облачная модель: GigaChat ---
CLOUD_PROVIDER=gigachat
GIGACHAT_AUTH_KEY=ваш_Authorization_key
GIGACHAT_MODEL=GigaChat
GIGACHAT_SCOPE=GIGACHAT_API_PERS

# Алиасы для совместимости с кодом
CLOUD_BASE_URL=https://gigachat.devices.sberbank.ru/api/v1
CLOUD_MODEL=GigaChat

# Тариф (USD за 1M токенов, пересчёт из рублёвого прайса Сбера на 17.12.2026)
CLOUD_PRICE_INPUT_PER_M=2.1
CLOUD_PRICE_OUTPUT_PER_M=2.1
```

Ключ GigaChat: https://developers.sber.ru/studio → проект → GigaChat API → Authorization key.

**Проверка перед запуском (опционально):**

```powershell
.\.venv\Scripts\python.exe Lab6\src\check_gigachat.py
```

**Запуск:**

```powershell
.\.venv\Scripts\python.exe Lab6\src\main.py
```

**Ожидаемое время:** ~10–15 минут (локальные 30 вызовов ≈ 9 мин, облачные 30 ≈ 12 с).

**Что появится в `Lab6/result/`:**

```text
raw_results.csv          60 строк × ~15 столбцов
raw_results.json         то же в JSON
summary.json             сводка по обоим провайдерам
cost.json                стоимость облака (30 / 1000 / 100000)
local_resources.json     ресурсы локальной модели
examples.md              примеры ответов
```

## Результат

Модель локальная: `google/gemma-4-26b-a4b-qat` (26B, QAT) через LM Studio.  
Модель облачная: `GigaChat` (Сбер), OpenAI-совместимый endpoint.  
`temperature=0.2`, `SYSTEM_PROMPT` одинаковый для обеих.

### Сводка (30 вызовов × 2 модели = 60 вызовов, 0 ошибок)

| Показатель | Локальная | Облачная (GigaChat) | Лучший |
|---|---:|---:|---|
| Вызовов | 30 | 30 | — |
| Ошибок | **0** | **0** | = |
| Средний score (0–2) | **1.84** | 1.44 | **Локальная** |
| Доля score=2 | **20/25 авто** (80 %) | 16/25 авто (64 %) | Локальная |
| Средняя latency, с | 17.44 | **0.40** | **Облачная** (в 43× быстрее) |
| Медиана latency, с | 9.65 | **0.30** | Облачная |
| Средний TTFT, с | 2.62 | **0.28** | Облачная |
| Скорость генерации, ток/с | 32 | ~40 | Облачная (незначительно) |
| Входные токены | 3 133 | 1 566 | Облачная (в 2× меньше) |
| Выходные токены | 16 753 | 713 | Облачная (в 23× меньше) |
| Стоимость 30 запросов | $0 (электричество/амортизация) | **$0.0048** | — |
| Стоимость 1 000 запросов | — | **$0.16** | — |
| Стоимость 100 000 запросов | — | **$15.95** | — |
| Работа без внешней сети | **Да** | Нет | Локальная |
| Риск передачи данных | **Низкий** | Средний (данные уходят Сберу) | Локальная |

### По типам заданий

| Тип | Локальная | GigaChat | Победитель |
|---|---:|---:|---|
| classification (T01–T05) | **15/15 = 2.0** | 12/15 = 2.0 (T01×3 провал) | **Локальная** |
| extraction (T06–T10) | 1.2 / 2 | 1.2 / 2 | = (обе одинаково) |
| analysis (T11–T15) | ручная оценка 2.0/2 (5/5) | ручная 1.6/2 (5/5) | **Локальная** |
| code (T16–T20) | **10/10 = 2.0** | 6/10 = 2.0 (T18=0, T19=0) | **Локальная** |

### Где разошлись

- **T01 classification**: локальная ответила `Normal` (верно), GigaChat **3 из 3 раза** ответила `suspicious` — ошибка калибровки на нормальном событии.
- **T18 code** (что выведет `x=5`): локальная — `4` (верно), GigaChat — `5` (ошибка, путает список с переменной).
- **T19 code** (mutable default): локальная — `[1]\n[1, 2]` (верно), GigaChat — `[1, 2]` (потеряла первый вывод).
- **T06 extraction**: локальная — `"failed login attempts"`, GigaChat — `"неудачная попытка входа"` — обе не совпали с эталоном `failed_login` (1.5 из 2).
- **T08 extraction**: обе неверно определили `source_ip` (эталон = null, т.к. в событии IP — это цель передачи, а не источник).

### Локальные ресурсы (Task 5, `local_resources.json`)

| Показатель | До | После | Во время генерации |
|---|---:|---:|---:|
| RAM, ГБ | 27.32 (86.4 %) | 27.34 (86.5 %) | 27.13 avg / 28.59 max |
| CPU, % | 1.3 | 1.9 | 8.4 avg / 17.0 max |
| VRAM, ГБ | 7.17 | 7.23 | 7.23 max (из 7.96) |
| GPU util, % | 1 | 0 | 17.4 avg / 27 max |

Модель почти полностью в VRAM (7.23 из 7.96 GB) — оставшихся ~0.7 GB хватает на KV-кэш для коротких ответов.

### Стоимость облака (`cost.json`)

- **30 запросов:** $0.0048 (1 566 in + 713 out токенов × $2.1/1M)
- **1 000 запросов:** $0.16
- **100 000 запросов:** $15.95
- **1 запрос:** ~$0.00016

При 10 000 запросах/сутки — **$1.6/сутки** облака против **$0 API** локальной (только электричество + амортизация).

## Вывод

В работе построен воспроизводимый стенд для сравнения локальной и облачной LLM на 30 вызовах (20 заданий × 4 типа, повторы для classification). Обе модели отработали **30 из 30 без ошибок**: локальная `google/gemma-4-26b-a4b-qat` дала средний score 1.84/2 (92 %), облачная GigaChat — 1.44/2 (72 %). По **качеству локальная выигрывает** (+0.40 балла, +16 п.п. по доле score=2), особенно на classification (15/15 против 12/15) и code (10/10 против 6/10). По **скорости облачная выигрывает в 43 раза** (0.40 против 17.44 с средней latency, TTFT 0.28 против 2.62 с) — это ключевое преимущество GigaChat. По **стоимости** облако даёт $0.16 за 1 000 запросов и $15.95 за 100 000; локальная — $0 API + электричество и амортизация GPU. По **безопасности** локальная выигрывает по приватности (данные не покидают ПК), облачная — по отсутствию капитальных затрат и эластичности. Интересный результат: обе модели одинаково плохо справились с extraction (1.2/2) — модель локально называет `event_type` по-русски, GigaChat выдаёт `"неудачная попытка входа"` вместо `failed_login`, а T08 неверно определяет `source_ip` (путает цель передачи с источником). GigaChat показала 3 системные ошибки на T01 (все 3 повтора — `suspicious` вместо `normal`) и 2 ошибки на code — это указывает на менее стабильное поведение на edge-кейсах. **Рекомендация по архитектуре:** для задач ИБ, где важны приватность и точность (классификация, анализ инцидентов), — **локальная модель**; для интерактивных задач и генерации кода при наличии обезличенного входа — **облачная GigaChat**; в промышленной системе — **гибрид** с детерминированной маршрутизацией по маркерам чувствительности (см. `Отчёт_ЛР6`). Ограничения эксперимента: (1) сравнивались модели разных классов (26B локально vs GigaChat-облако, размер не раскрыт Сбером), поэтому «честное» сравнение по качеству условно; (2) 30 вызовов — малая выборка, для production нужно 100+; (3) analysis T11–T15 оценены ручной рубрикой по одному прогону без повторов; (4) cost рассчитан по тарифу GigaChat, пересчитанному в USD (~2.1 USD/1M), точные рубли — в ЛК Сбера; (5) не измерялась пропускная способность (запросов/мин) при параллельных вызовах. Требования ИБ соблюдены: синтетические данные, ключи в `.env`, локальный сервер слушает только `localhost:1234`.
