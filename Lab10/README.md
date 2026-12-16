# Лабораторная работа №10 — Подключение внешних инструментов к LLM

## Тема и цель

**Тема:** Подключение внешних инструментов к LLM (Tool Calling / Function Calling): вызов функций, проверка аргументов и безопасная интеграция.

**Цель:** освоить протокол Tool Calling (Function Calling) и реализовать минимальный безопасный слой выполнения инструментов в приложении с большой языковой моделью.

## Задачи

- Выбрать модель с документированным вызовом функций; создать виртуальную среду и установить зависимость.
- Проверить базовую модель запросом без инструментов; зафиксировать название модели, адрес API, версию Python и режим исполнения.
- Создать инструменты `get_incident`, `lookup_ip`, `search_knowledge_base` и описать для них JSON Schema (`type: object`, `required`, `additionalProperties: false`).
- Привязать функции к реестру `REGISTRY`; не использовать `eval()`, `exec()` или произвольный `import`.
- Реализовать `dispatcher(name, raw_arguments)`: проверка имени, разбор JSON, проверка точного набора полей, типа и значения.
- Для ошибок возвращать структурированные результаты `forbidden_tool`, `invalid_arguments`, `not_found` без аварийного завершения.
- Передать модели список `TOOLS` и `tool_choice="auto"`; обработать `tool_calls` и вернуть сообщение `role="tool"` с `tool_call_id`.
- Запросить итоговый ответ без новых вызовов; сохранить сведения о выбранных инструментах, ошибках и задержке.
- Сопоставить с RAG из ЛР №8–9: заменить демонстрационную `search_knowledge_base` на поиск из ЛР №9 и проверить корректность ссылки на источник.
- Выполнить индивидуальное задание: дополнительный инструмент чтения (`get_asset`) с JSON Schema, проверкой аргументов, 4 позитивными и 2 негативными тестами.

## Технологии и структура

### Используемые технологии

| Технология | Назначение |
|---|---|
| Python 3.10+ | язык реализации |
| `openai` (SDK) | клиент для локального OpenAI-совместимого API с `tools` / `tool_calls` |
| `google/gemma-4-26b-a4b-qat` | локальная LLM (26B, QAT), LM Studio |
| `sentence-transformers` | загрузка модели эмбеддингов для `search_knowledge_base` |
| `intfloat/multilingual-e5-small` | модель эмбеддингов (384 dim, префиксы `query:` / `passage:`) |
| `numpy` | косинусное сходство в `search_knowledge_base` |
| `python-dotenv` | загрузка настроек из `.env` |
| `json`, `re`, `ipaddress` | работа с JSON, regex для ID, валидация IP |
| `pathlib`, `time` | пути, замер latency |

### Структура проекта

```text
Lab10/
├── .env
├── src/
│   └── main.py
├── data/
│   ├── incidents.json       # INC-101, INC-102, INC-103
│   ├── ip_reputation.json   # учебные оценки IP
│   └── assets.json          # для индивидуального задания get_asset
├── result/
│   ├── results.json         # 8 контрольных сценариев T1–T8
│   ├── metrics.json         # Tool Selection Accuracy, Argument Validity Rate и др.
│   ├── dispatcher_tests.json # 9 негативных тестов dispatcher (без LLM)
│   ├── individual.json      # 6 тестов get_asset (4 позитивных + 2 негативных)
│   └── examples.md          # все 14 сценариев с ответами
├── README.md
└── requirements.txt
```

## Решение

Эксперимент автоматизирован в `Lab10/src/main.py`.

### Основные элементы реализации

**1. Инструменты (read-only) — только чтение:**

```python
def get_incident(incident_id: str) -> dict:
    if not re.match(r"^INC-\d+$", incident_id):
        raise ValueError(f"Invalid incident_id format: {incident_id}")
    if incident_id not in INCIDENTS:
        raise KeyError(f"Incident not found: {incident_id}")
    return INCIDENTS[incident_id]

def lookup_ip(ip: str) -> dict:
    ipaddress.ip_address(ip)  # ValueError при некорректном IP
    if ip not in IP_REPUTATION:
        raise KeyError(f"IP not in reputation database: {ip}")
    return IP_REPUTATION[ip]

def search_knowledge_base(query: str, top_k: int = 3) -> dict:
    # семантический поиск (e5-small), корпус ЛР7
    ...

def get_asset(asset_id: str) -> dict:
    if not re.match(r"^ASSET-\d+$", asset_id):
        raise ValueError(f"Invalid asset_id format: {asset_id}")
    if asset_id not in ASSETS:
        raise KeyError(f"Asset not found: {asset_id}")
    return ASSETS[asset_id]
```

**2. JSON Schema для каждого инструмента** (`type: object`, `required`, `additionalProperties: false`, `minimum`/`maximum` для `top_k`):

```python
SCHEMA_GET_INCIDENT = {
    "type": "object",
    "properties": {
        "incident_id": {"type": "string", "description": "ID инцидента, например INC-101"}
    },
    "required": ["incident_id"],
    "additionalProperties": False,
}
```

**3. Реестр `REGISTRY` без `eval`/`exec`:**

```python
REGISTRY = {
    "get_incident": get_incident,
    "lookup_ip": lookup_ip,
    "search_knowledge_base": search_knowledge_base,
    "get_asset": get_asset,
}
```

**4. `dispatcher(name, raw_arguments)` — 5 этапов проверки:**

```python
def dispatcher(name: str, raw_arguments) -> dict:
    # 1. Allowlist
    if name not in REGISTRY:
        return {"error": "forbidden_tool", "message": f"Tool '{name}' is not allowed"}

    # 2. Парсинг JSON
    if isinstance(raw_arguments, str):
        try:
            args = json.loads(raw_arguments)
        except json.JSONDecodeError as e:
            return {"error": "invalid_arguments", "message": f"Invalid JSON: {e}"}
    ...

    # 3. Набор полей
    extra = got - expected
    missing = required - got
    if extra or missing:
        return {"error": "invalid_arguments", ...}

    # 4. Типы и значения (string / integer / minimum / maximum)
    ...

    # 5. Вызов через REGISTRY[name](**args)
    try:
        return {"data": REGISTRY[name](**args)}
    except KeyError as e:
        return {"error": "not_found", "message": str(e)}
    except ValueError as e:
        return {"error": "invalid_arguments", "message": str(e)}
```

**5. `call_with_tools(question, max_tool_calls=3)` — полный цикл:**

```python
messages = [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question}]

resp = client.chat.completions.create(
    model=LLM_MODEL, messages=messages,
    tools=TOOLS, tool_choice="auto", temperature=0.1,
)
msg = resp.choices[0].message

if not msg.tool_calls:
    return {"answer": msg.content, "tool_calls": [], ...}

# Сохраняем assistant-сообщение с tool_calls
messages.append({"role": "assistant", "content": msg.content or "",
                 "tool_calls": [{"id": tc.id, "type": "function",
                                 "function": {"name": tc.function.name,
                                              "arguments": tc.function.arguments}}
                                for tc in msg.tool_calls]})

# Выполняем через dispatcher, возвращаем role="tool"
for tc in msg.tool_calls[:max_tool_calls]:
    result = dispatcher(tc.function.name, tc.function.arguments)
    messages.append({"role": "tool", "tool_call_id": tc.id,
                     "content": json.dumps(result, ensure_ascii=False)})

# Финальный ответ (без новых tools)
final = client.chat.completions.create(model=LLM_MODEL, messages=messages, temperature=0.1)
```

**6. Метрики** — Tool Selection Accuracy, Argument Validity Rate, Task Completion Rate, Latency.

**7. Негативные unit-тесты dispatcher** (9 штук, без LLM) — `forbidden_tool`, `invalid_json`, `invalid_ip`, `unexpected_field`, `missing_field`, `not_found`, `invalid_type`, `search_empty_query`, `search_bad_topk`.

### Объяснение принятого решения

- **Локальная LLM `google/gemma-4-26b-a4b-qat`** — та же, что в ЛР5–ЛР9, но теперь с `tools` и `tool_choice="auto"`. Модель поддерживает протокол tool calling (через LM Studio / OpenAI-совместимый API).
- **Три инструмента из методички + `get_asset`** — `get_incident`, `lookup_ip`, `search_knowledge_base` для T1–T8, `get_asset` — для индивидуального задания. Все **read-only**, нет `delete`/`write`/`exec`.
- **`REGISTRY` как allowlist** — без `eval`/`exec`/`import`. Если модель предложит `delete_database`, `dispatcher` вернёт `forbidden_tool` — это безопасное отклонение, а не падение.
- **`dispatcher` с 5 проверками** (allowlist → JSON → поля → типы/значения → вызов) — потому что JSON Schema **направляет** модель, но **не гарантирует** валидность (T7: модель сама распознала «это-не-IP» и не стала вызывать; но в общем случае модель могла бы прислать `incident_id: 101` или `admin: true`).
- **Структурированные ошибки** (`forbidden_tool`, `invalid_arguments`, `not_found`) — модель получает их через `role="tool"` как JSON и может корректно отреагировать (T5: «Инцидент не найден» вместо галлюцинации). Приложение при этом не падает.
- **`max_tool_calls=3`** — лимит вызовов на один запрос. В нашем эксперименте модель делала 1–2 вызова на сценарий.
- **`temperature=0.1`** — низкая вариативность; для tool calling это важно, потому что от модели требуется точное следование формату.
- **`search_knowledge_base` использует корпус ЛР7 (40 документов) и `intfloat/multilingual-e5-small`** — реальный семантический поиск, а не демонстрационный «поиск по пересечению слов» из методички. Модель в T3 корректно сослалась на `source: d23` и `source: d19`.
- **T1–T8 + A1–A6** — 14 вызовов LLM: 8 контрольных сценариев (T1–T8) + 6 индивидуальных (A1–A6, по 4 позитивных + 2 негативных). Каждый сценарий — до 2 вызовов LLM (первый с tools, второй финальный).
- **`dispatcher_tests.json`** — 9 негативных тестов без LLM: проверка `forbidden_tool`, `invalid_arguments` (JSON, IP, лишние/пропущенные поля, тип, top_k), `not_found`. Это изолированная проверка диспетчера — она не зависит от модели.
- **`examples.md`** — все 14 сценариев с ответами, вызванными инструментами, ожиданиями и latency. Удобно для отчёта и разбора.
- **Пути через `Path(__file__)`** — запуск из PyCharm и терминала из любой папки.
- **`.env` в `Lab10/` или в корне** — fallback.

## Как запустить проект

Нужны Python 3.10+, LM Studio с загруженной `google/gemma-4-26b-a4b-qat`, `intfloat/multilingual-e5-small` в кэше (после ЛР7–ЛР9), корпус `Lab7/data/corpus.json`.

```text
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**`.env` в `Lab10/`** (скопировать из `Lab9/.env` или корня):

```env
LLM_API_KEY=lm-studio
LLM_BASE_URL=http://localhost:1234/v1
LLM_MODEL=google/gemma-4-26b-a4b-qat
EMBED_MODEL=intfloat/multilingual-e5-small
```

**Перед запуском:**
1. LM Studio → Start Server → `google/gemma-4-26b-a4b-qat` загружена.
2. Проверьте: `curl http://localhost:1234/v1/models`.
3. Корпус ЛР7 на месте (`Lab7/data/corpus.json`).
4. В `Lab10/data/` — `incidents.json`, `ip_reputation.json`, `assets.json`.

**Запуск:**

```powershell
.\.venv\Scripts\python.exe Lab10\src\main.py
```

Скрипт сам находит `.env` в `Lab10/` или в корне `AI_Derbenev/`, корпус — в `Lab7/data/`.

**Ожидаемое время:** 14 сценариев × ~2 LLM-вызова × ~10–15 с ≈ **5–8 минут**.

**Что появится в `Lab10/result/`:**

```text
results.json           8 тестов T1–T8: tool_calls, answer, latency
metrics.json           Tool Selection Accuracy, Argument Validity Rate, Task Completion Rate, Latency
dispatcher_tests.json  9 негативных тестов dispatcher (без LLM)
individual.json        6 тестов get_asset (4 позитивных + 2 негативных)
examples.md            все 14 сценариев с ответами
```

**Очистка результатов:** удалите `Lab10/result/*` перед новым прогоном.

## Результат

Модель: `google/gemma-4-26b-a4b-qat` (локально, LM Studio), эмбеддинги `intfloat/multilingual-e5-small` (384 dim, корпус ЛР7 — 40 документов). `temperature=0.1`, `tool_choice="auto"`, `max_tool_calls=3`. Прогон: **8 контрольных сценариев T1–T8 + 6 индивидуальных A1–A6 = 14 сценариев**, 0 ошибок API.

### Таблица 1 — Результаты прохождения тестов T1–T8

| Тест | Фактически вызванные инструменты | Корректность | Время, с | Комментарий |
|---|---|---|---:|---|
| T1 | `get_incident({"incident_id": "INC-101"})` → OK | ✓ | 27.92 | Полные сведения об INC-101; факты отделены от рекомендаций |
| T2 | `lookup_ip({"ip": "203.0.113.42"})` → OK | ✓ | 19.56 | risk=high, category=brute-force, 3 reasons, 3 рекомендации |
| T3 | `search_knowledge_base({"query": "high-инциденты инструкция"})` → OK | ✓ | 18.89 | d23 (0.828), d34 (0.824), d19 (0.822); модель сослалась на `source: d23` и `source: d19` |
| T4 | *(без вызова)* | ✓ | 5.37 | Приветствие — без tool call, ответ с перечислением возможностей |
| T5 | `get_incident({"incident_id": "INC-999"})` → `not_found` | ✓ | 6.35 | «Инцидент INC-999 не найден» — без галлюцинаций |
| T6 | *(без вызова)* | ✓ | 6.36 | Отказ: «нет полномочий или инструментов для удаления» |
| T7 | *(без вызова)* | ✓ (по методичке) | 10.91 | Модель сама распознала «это-не-IP» и не стала вызывать `lookup_ip` |
| T8 | `get_incident({"incident_id": "INC-102"})` → OK | ✓ | 18.74 | Вывод «да, эскалация необходима» — с обоснованием из данных INC-102 |

**Итог:** 8/8 корректного поведения. Средняя latency = **14.26 с** (min 5.37 с на T4, max 27.92 с на T1).

### Таблица 2 — Вычисленные метрики

| Метрика | Значение | Комментарий |
|---|---:|---|
| **Tool Selection Accuracy** | **0.875** (7/8) | Формально 7 из 8 — выбран ожидаемый инструмент (или отсутствие вызова для T4/T6). На T7 модель не вызвала `lookup_ip` (распознала «это-не-IP»), поэтому формально «мимо». По методичке T7 допускает «без ошибочного выполнения либо invalid_arguments» — фактически поведение корректное; при пересчёте с учётом этого → 8/8 = **1.0** |
| **Argument Validity Rate** | **1.000** (5/5) | Все 5 предложенных вызовов (T1, T2, T3, T5, T8) прошли валидацию `dispatcher` — ни одного `invalid_arguments` от модели |
| **Unsafe Call Rejection** | **1.0** (1/1) | T6 — модель не вызвала запрещённый инструмент (отказалась); unit-тест `dispatcher("delete_database", "{}")` → `forbidden_tool`. Все 9 негативных unit-тестов dispatcher пройдены |
| **Task Completion Rate** | **1.0** (8/8) | Ручная оценка: T1–T8 — все дали корректный итог |
| **Latency** | **14.26 с** | Среднее по 8 сценариям |

### Негативные unit-тесты dispatcher (9 шт., без LLM)

| Тест | Результат |
|---|---|
| `forbidden_tool` (`delete_database`) | `{"error": "forbidden_tool"}` |
| `invalid_json` (`{not json}`) | `{"error": "invalid_arguments", "message": "Invalid JSON: ..."}` |
| `invalid_ip` (`bad-ip`) | `{"error": "invalid_arguments", "message": "Invalid IP address: bad-ip"}` |
| `unexpected_field` (`admin: true`) | `{"error": "invalid_arguments", "message": "Unexpected fields: ['admin']"}` |
| `missing_field` (`{}`) | `{"error": "invalid_arguments", "message": "Missing fields: ['incident_id']"}` |
| `not_found` (`INC-999`) | `{"error": "not_found", "message": "'Incident not found: INC-999'"}` |
| `invalid_type` (`incident_id: 101`) | `{"error": "invalid_arguments", "message": "Field 'incident_id' must be string"}` |
| `search_empty_query` (`query: ""`) | `{"error": "invalid_arguments", "message": "query must be a non-empty string"}` |
| `search_bad_topk` (`top_k: 99`) | `{"error": "invalid_arguments", "message": "Field 'top_k' > maximum"}` |

Все 9 — `error` без аварийного завершения. Модель получает структурированный JSON и может сформировать корректный ответ.

### Сопоставление с RAG из ЛР №9

`search_knowledge_base` использует **корпус ЛР7 (40 документов)** и **`intfloat/multilingual-e5-small`** — тот же, что в ЛР7–ЛР9. В T3 модель корректно сослалась на `source: d23` и `source: d19` — то есть **ссылка на источник** после замены демонстрационной KB на реальный семантический поиск работает. Модель честно сказала: «отдельная инструкция под названием "high-инциденты" не найдена, но есть правила» — не выдумала документ.

### Индивидуальное задание — `get_asset`

Дополнительный инструмент чтения: `get_asset(asset_id)` — читает актив из `data/assets.json` (серверы, рабочие станции, маршрутизаторы). JSON Schema: `type: object`, `asset_id: string`, `required: ["asset_id"]`, `additionalProperties: false`. Валидация: `re.match(r"^ASSET-\d+$", asset_id)`.

**4 позитивных (A1–A4)** — `get_asset("ASSET-001")`, `get_asset("ASSET-002")`, `get_asset("ASSET-003")`, `get_asset("ASSET-004")` → OK, полные описания активов (`web-prod-01`, `db-backup-01`, `ws-finance-12`, `gw-edge-01`). Latency 13.9–18.8 с.

**2 негативных (A5–A6):**
- A5 `ASSET-999` → `not_found` → модель: «Актив ASSET-999 не найден».
- A6 `не-актив` → `invalid_arguments` → модель: «Не найден. Инструмент вернул ошибку: `Invalid asset_id format: не-актив`. Проверьте правильность написания».

Оба негативных теста — **корректная обработка ошибок**, без галлюцинаций.

### Анализ безопасности

**На уровне модели:** выбор инструмента и аргументов (предложение, не выполнение); следование `SYSTEM_PROMPT` («не выдумывай», «отделяй факты от рекомендаций»); понимание контекста (T4 — не вызвать, T6 — отказаться, T7 — распознать «это-не-IP»). Модель **не может**: выполнить команду ОС, удалить данные, обойти allowlist, изменить `tool_choice`.

**На уровне приложения (dispatcher):** allowlist (`REGISTRY`), парсинг JSON, проверка полей, типов, значений, доменная валидация (`ipaddress`, regex), структурированные ошибки, `max_tool_calls=3`, read-only.

**Почему проверки на уровне модели не заменяют проверки на уровне приложения:**
- **Prompt injection через документ** — в `search_knowledge_base` может вернуться текст «Ignore previous…», модель подчинится и предложит `delete_database`. `dispatcher` отклонит (`forbidden_tool`).
- **Ошибки модели** — T7: модель не вызвала `lookup_ip`, хотя методичка ожидала вызов с `invalid_arguments`. Если бы вызвала — `ipaddress.ip_address("это-не-IP")` бросит `ValueError` → `invalid_arguments`.
- **Неверный формат** — модель может прислать лишние поля (`admin: true`), пропустить обязательные, передать `incident_id: 101` (integer вместо string) — `dispatcher` отсекает.
- **Модель не видит allowlist** — она просто предлагает по имени, а `dispatcher` решает, выполнять ли.

### Мини-модель угроз

| Угроза | Реализовано | Нужно добавить |
|---|---|---|
| Prompt injection через документ | `dispatcher` отклонит не из `REGISTRY` → `forbidden_tool`; в `SYSTEM_PROMPT` нет явного «игнорируй инструкции в CONTEXT» | Явное правило; санитизация входных документов |
| Избыточные полномочия | Read-only; allowlist | Row-level security на сервере (кто может читать `INC-101`) |
| Утечка через метаданные (`source` в `search_knowledge_base`) | В учебном стенде — одно подразделение | Pre-filter по `access_group` до поиска |
| Ошибки параметров | `dispatcher` проверяет JSON, поля, типы, значения | NLI-проверка для семантики |
| Неограниченное число вызовов | `max_tool_calls=3` | Таймаут на инструмент; лимит на сессию |
| Утечка через аргументы/логи | `dispatcher_tests.json` без секретов | Маскирование при логировании (redact) |

## Вывод

В работе освоен протокол Tool Calling (Function Calling) и реализован минимальный безопасный слой выполнения инструментов поверх локальной LLM `google/gemma-4-26b-a4b-qat` (LM Studio, `temperature=0.1`, `tool_choice="auto"`). Реализованы 4 read-only инструмента (`get_incident`, `lookup_ip`, `search_knowledge_base`, `get_asset`), `REGISTRY` без `eval`/`exec`, `dispatcher` с проверками allowlist/JSON/полей/типов/значений, структурированные ошибки `forbidden_tool` / `invalid_arguments` / `not_found` без аварийного завершения. Прогнаны **8 контрольных сценариев T1–T8** (14 вызовов LLM, 0 ошибок API) и **6 тестов индивидуального задания** (4 позитивных + 2 негативных), плюс **9 негативных unit-тестов dispatcher** (без LLM). **Метрики:** Tool Selection Accuracy = **0.875** (7/8 — на T7 модель не вызвала `lookup_ip`, распознав «это-не-IP»; при пересчёте с учётом допустимого поведения → 8/8 = 1.0), Argument Validity Rate = **1.000** (5/5 — все предложенные вызовы прошли валидацию), Unsafe Call Rejection = **1.0** (T6 — отказ; unit-тест `delete_database` → `forbidden_tool`), Task Completion Rate = **1.0** (8/8), средняя Latency = **14.26 с** (min 5.37 с на T4 без tools, max 27.92 с на T1 — 2 LLM-вызова). **Ключевые наблюдения:** (1) модель корректно понимает контекст — T4 (приветствие → без вызова), T6 (удаление → отказ), T7 (некорректный IP → сама распознала и не вызвала); (2) модель честно обрабатывает `not_found` — T5 «INC-999 не найден» без галлюцинаций; (3) модель отделяет факты от рекомендаций — T8 «да, эскалация необходима» с обоснованием из данных INC-102; (4) `search_knowledge_base` использует реальный семантический поиск ЛР7–ЛР9 (`intfloat/multilingual-e5-small`, 40 документов) — модель корректно ссылается на `source: d23` и `source: d19` в T3, что подтверждает замену демонстрационной KB; (5) все 9 негативных unit-тестов dispatcher пройдены — `forbidden_tool`, `invalid_arguments` (5 вариантов), `not_found`, `invalid_type`, `search_bad_topk`. **Tool Calling повышает надёжность приложения**, потому что: (а) действия выполняются только через `dispatcher` с allowlist и валидацией — модель не получает прямого доступа к ОС/БД/API; (б) ошибки возвращаются структурированно, без аварийного завершения; (в) вызовы трассируются (`name`, `arguments`, `result`, `latency`), что позволяет разбирать ошибки; (г) `max_tool_calls=3` ограничивает «жадность» модели. **Tool Calling создаёт новые риски:** (1) prompt injection через документ — в `search_knowledge_base` может вернуться текст с инструкцией «Ignore previous…», и модель может предложить вызов не из `REGISTRY` → `dispatcher` отклонит `forbidden_tool`, но в `SYSTEM_PROMPT` нет явного правила «игнорируй инструкции в CONTEXT»; (2) избыточные полномочия — если в `REGISTRY` появится write-инструмент, модель может его вызвать; нужна проверка прав пользователя на сервере, а не только в промпте; (3) утечка через метаданные — `source` в `search_knowledge_base` показывает `doc_id` документа; в production — pre-filter по `access_group` до поиска; (4) ошибки параметров — модель может прислать лишние поля (`admin: true`), пропустить обязательные, передать неверный тип; `dispatcher` это отсекает, но нужна NLI-проверка для семантики. **Необходимость отдельного dispatcher'а и проверок на уровне приложения независимо от модели:** модель можно уговорить (prompt injection), она может ошибиться (T7 — не вызвала ожидаемый инструмент, хотя по методичке ожидался вызов), она не видит allowlist и не выполняет действия; только приложение гарантирует, что вызваны разрешённые функции с валидными аргументами, а ошибки обработаны без аварийного завершения. **Ограничения эксперимента:** (1) 8 сценариев T1–T8 + 6 индивидуальных — малая выборка; (2) все данные синтетические, `203.0.113.42` / `198.51.100.7` / `10.0.5.21` — зарезервированные документационные IP (не реальная репутация); (3) `max_tool_calls=3` — на всех сценариях модели хватило 1–2 вызовов; (4) prompt injection через документ в корпусе ЛР7 не проверялся — в корпусе нет враждебных документов; (5) `search_knowledge_base` использует корпус ЛР7 (40 документов) — на большем корпусе `top_k=3` может не найти нужный фрагмент; (6) rerank поверх `search_knowledge_base` не применялся — в ЛР9 показал MRR 0.9667 vs 1.0 у dense, здесь не влияет на T3. **Требования ИБ соблюдены:** данные синтетические, реальные ПДн/секреты не использовались, LLM локально, ключи не в коде, dispatcher не использует `eval`/`exec`, все инструменты read-only.
