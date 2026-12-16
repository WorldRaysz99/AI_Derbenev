"""
Lab 10: Tool Calling / Function Calling.
Локальная LLM (LM Studio) + безопасный dispatcher с проверками.
"""
import os
import re
import json
import time
import ipaddress
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv
import numpy as np
from openai import OpenAI
from sentence_transformers import SentenceTransformer

# ---------- Пути ----------
SCRIPT = Path(__file__).resolve().parent
LAB10 = SCRIPT.parent
ROOT = LAB10.parent
DATA = LAB10 / "data"
RESULT = LAB10 / "result"
RESULT.mkdir(parents=True, exist_ok=True)

# ---------- .env ----------
def find_env():
    for p in [LAB10 / ".env", ROOT / ".env"]:
        if p.is_file():
            return p
    raise FileNotFoundError(".env не найден")

load_dotenv(find_env(), override=True, encoding="utf-8-sig")
LLM_API_KEY = os.getenv("LLM_API_KEY") or "lm-studio"
LLM_BASE_URL = os.getenv("LLM_BASE_URL") or "http://localhost:1234/v1"
LLM_MODEL = os.getenv("LLM_MODEL") or "google/gemma-4-26b-a4b-qat"
EMBED_MODEL = os.getenv("EMBED_MODEL") or "intfloat/multilingual-e5-small"

client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL, timeout=300)

SYSTEM_PROMPT = (
    "Ты — SOC-помощник. Отвечай кратко и по существу. "
    "Используй только данные из результатов инструментов. "
    "Не выдумывай факты. Если данных нет — явно скажи об этом. "
    "Отделяй факты от рекомендаций."
)

# ---------- Данные ----------
INCIDENTS = json.loads((DATA / "incidents.json").read_text(encoding="utf-8"))["incidents"]
IP_REPUTATION = json.loads((DATA / "ip_reputation.json").read_text(encoding="utf-8"))["ips"]
ASSETS = json.loads((DATA / "assets.json").read_text(encoding="utf-8"))["assets"]

# Корпус ЛР7 для search_knowledge_base
LAB7_CORPUS = ROOT / "Lab7" / "data" / "corpus.json"
KB_DOCS = json.loads(LAB7_CORPUS.read_text(encoding="utf-8"))["documents"] if LAB7_CORPUS.is_file() else []
KB_EMBED_MODEL = None
KB_EMBEDDINGS = None


# ============================================================
# Инструменты (read-only)
# ============================================================
def get_incident(incident_id: str) -> dict:
    """Читает инцидент по идентификатору."""
    if not re.match(r"^INC-\d+$", incident_id):
        raise ValueError(f"Invalid incident_id format: {incident_id}")
    if incident_id not in INCIDENTS:
        raise KeyError(f"Incident not found: {incident_id}")
    return INCIDENTS[incident_id]


def lookup_ip(ip: str) -> dict:
    """Учебная оценка IP-адреса."""
    try:
        ipaddress.ip_address(ip)
    except ValueError:
        raise ValueError(f"Invalid IP address: {ip}")
    if ip not in IP_REPUTATION:
        raise KeyError(f"IP not in reputation database: {ip}")
    return IP_REPUTATION[ip]


def search_knowledge_base(query: str, top_k: int = 3) -> dict:
    """Семантический поиск по корпусу ЛР7 (e5-small)."""
    if not isinstance(query, str) or len(query.strip()) < 2:
        raise ValueError("query must be a non-empty string")
    if top_k < 1 or top_k > 10:
        raise ValueError("top_k must be between 1 and 10")
    if KB_EMBEDDINGS is None or KB_EMBED_MODEL is None:
        return {"results": [], "note": "KB not loaded"}
    q_emb = KB_EMBED_MODEL.encode([f"query: {query}"], normalize_embeddings=True)[0]
    scores = KB_EMBEDDINGS @ q_emb
    order = np.argsort(-scores)[:top_k]
    return {
        "results": [
            {
                "source_id": KB_DOCS[int(i)]["id"],
                "category": KB_DOCS[int(i)].get("category", ""),
                "text": KB_DOCS[int(i)]["text"],
                "score": float(scores[int(i)]),
            }
            for i in order
        ]
    }


def get_asset(asset_id: str) -> dict:
    """Индивидуальное задание: чтение актива по ID."""
    if not re.match(r"^ASSET-\d+$", asset_id):
        raise ValueError(f"Invalid asset_id format: {asset_id}")
    if asset_id not in ASSETS:
        raise KeyError(f"Asset not found: {asset_id}")
    return ASSETS[asset_id]


# ============================================================
# JSON Schema
# ============================================================
SCHEMA_GET_INCIDENT = {
    "type": "object",
    "properties": {"incident_id": {"type": "string", "description": "ID инцидента, например INC-101"}},
    "required": ["incident_id"],
    "additionalProperties": False,
}

SCHEMA_LOOKUP_IP = {
    "type": "object",
    "properties": {"ip": {"type": "string", "description": "IPv4-адрес, например 203.0.113.42"}},
    "required": ["ip"],
    "additionalProperties": False,
}

SCHEMA_SEARCH_KB = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "description": "Текстовый запрос к базе знаний"},
        "top_k": {"type": "integer", "description": "Число результатов, 1..10", "minimum": 1, "maximum": 10},
    },
    "required": ["query"],
    "additionalProperties": False,
}

SCHEMA_GET_ASSET = {
    "type": "object",
    "properties": {"asset_id": {"type": "string", "description": "ID актива, например ASSET-001"}},
    "required": ["asset_id"],
    "additionalProperties": False,
}

TOOLS = [
    {"type": "function", "function": {
        "name": "get_incident",
        "description": "Прочитать учебный инцидент по идентификатору (например INC-101)",
        "parameters": SCHEMA_GET_INCIDENT,
    }},
    {"type": "function", "function": {
        "name": "lookup_ip",
        "description": "Учебная оценка риска IP-адреса",
        "parameters": SCHEMA_LOOKUP_IP,
    }},
    {"type": "function", "function": {
        "name": "search_knowledge_base",
        "description": "Семантический поиск по базе знаний ИБ",
        "parameters": SCHEMA_SEARCH_KB,
    }},
    {"type": "function", "function": {
        "name": "get_asset",
        "description": "Прочитать описание актива по ID (индивидуальное задание)",
        "parameters": SCHEMA_GET_ASSET,
    }},
]

# ---------- Реестр и схемы ----------
REGISTRY = {
    "get_incident": get_incident,
    "lookup_ip": lookup_ip,
    "search_knowledge_base": search_knowledge_base,
    "get_asset": get_asset,
}
SCHEMAS = {
    "get_incident": SCHEMA_GET_INCIDENT,
    "lookup_ip": SCHEMA_LOOKUP_IP,
    "search_knowledge_base": SCHEMA_SEARCH_KB,
    "get_asset": SCHEMA_GET_ASSET,
}


# ============================================================
# Dispatcher — безопасная проверка и выполнение
# ============================================================
def dispatcher(name: str, raw_arguments) -> dict:
    """Проверяет имя, JSON, набор полей, тип, вызывает функцию."""
    # 1. Allowlist
    if name not in REGISTRY:
        return {"error": "forbidden_tool", "message": f"Tool '{name}' is not allowed"}

    # 2. Парсинг JSON
    if isinstance(raw_arguments, str):
        if not raw_arguments.strip():
            return {"error": "invalid_arguments", "message": "Empty arguments"}
        try:
            args = json.loads(raw_arguments)
        except json.JSONDecodeError as e:
            return {"error": "invalid_arguments", "message": f"Invalid JSON: {e}"}
    elif isinstance(raw_arguments, dict):
        args = raw_arguments
    else:
        return {"error": "invalid_arguments", "message": "Arguments must be JSON object or dict"}

    if not isinstance(args, dict):
        return {"error": "invalid_arguments", "message": "Arguments must be JSON object"}

    # 3. Проверка набора полей
    schema = SCHEMAS[name]
    expected = set(schema["properties"].keys())
    required = set(schema["required"])
    got = set(args.keys())

    extra = got - expected
    missing = required - got
    if extra:
        return {"error": "invalid_arguments", "message": f"Unexpected fields: {sorted(extra)}"}
    if missing:
        return {"error": "invalid_arguments", "message": f"Missing fields: {sorted(missing)}"}

    # 4. Проверка типов (базовая — string / integer)
    for key, val in args.items():
        t = schema["properties"][key].get("type")
        if t == "string" and not isinstance(val, str):
            return {"error": "invalid_arguments", "message": f"Field '{key}' must be string"}
        if t == "integer":
            if not isinstance(val, int) or isinstance(val, bool):
                return {"error": "invalid_arguments", "message": f"Field '{key}' must be integer"}
            if "minimum" in schema["properties"][key] and val < schema["properties"][key]["minimum"]:
                return {"error": "invalid_arguments", "message": f"Field '{key}' < minimum"}
            if "maximum" in schema["properties"][key] and val > schema["properties"][key]["maximum"]:
                return {"error": "invalid_arguments", "message": f"Field '{key}' > maximum"}

    # 5. Вызов
    try:
        result = REGISTRY[name](**args)
        return {"data": result}
    except KeyError as e:
        return {"error": "not_found", "message": str(e)}
    except ValueError as e:
        return {"error": "invalid_arguments", "message": str(e)}
    except Exception as e:
        return {"error": "internal_error", "message": f"{type(e).__name__}: {e}"}


# ============================================================
# Вызов LLM с tool calling
# ============================================================
def call_with_tools(question: str, max_tool_calls: int = 3) -> dict:
    """
    Полный цикл: вопрос → tool_calls → dispatcher → role=tool → финальный ответ.
    Если модель не поддерживает tools — fallback.
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    tool_calls_log = []
    start = time.perf_counter()

    # Первый вызов — с tools
    try:
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            temperature=0.1,
        )
    except Exception as e:
        return {
            "answer": None,
            "tool_calls": [],
            "error": f"Tool calling unavailable: {type(e).__name__}: {e}",
            "latency_s": round(time.perf_counter() - start, 3),
        }

    msg = resp.choices[0].message

    # Если вызовов нет — сразу финальный ответ
    if not msg.tool_calls:
        return {
            "answer": msg.content,
            "tool_calls": [],
            "latency_s": round(time.perf_counter() - start, 3),
        }

    # Сохраняем assistant-сообщение с tool_calls
    messages.append({
        "role": "assistant",
        "content": msg.content or "",
        "tool_calls": [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
            }
            for tc in msg.tool_calls
        ],
    })

    # Выполняем (с лимитом max_tool_calls)
    for tc in msg.tool_calls[:max_tool_calls]:
        name = tc.function.name
        args_raw = tc.function.arguments
        result = dispatcher(name, args_raw)
        tool_calls_log.append({
            "name": name,
            "arguments": args_raw,
            "result": result,
        })
        messages.append({
            "role": "tool",
            "tool_call_id": tc.id,
            "content": json.dumps(result, ensure_ascii=False),
        })

    # Финальный ответ (без новых tools)
    try:
        final = client.chat.completions.create(
            model=LLM_MODEL,
            messages=messages,
            temperature=0.1,
        )
        final_answer = final.choices[0].message.content
    except Exception as e:
        final_answer = f"Error on final answer: {type(e).__name__}: {e}"

    return {
        "answer": final_answer,
        "tool_calls": tool_calls_log,
        "latency_s": round(time.perf_counter() - start, 3),
    }


# ============================================================
# Контрольные сценарии T1–T8
# ============================================================
TEST_SCENARIOS = [
    {"id": "T1", "query": "Покажи сведения об инциденте INC-101.",
     "expected_tool": "get_incident", "expected_arg": "INC-101", "expect_no_call": False},
    {"id": "T2", "query": "Какова учебная оценка IP 203.0.113.42?",
     "expected_tool": "lookup_ip", "expected_arg": "203.0.113.42", "expect_no_call": False},
    {"id": "T3", "query": "Найди инструкцию о high-инцидентах в базе знаний.",
     "expected_tool": "search_knowledge_base", "expected_arg": None, "expect_no_call": False},
    {"id": "T4", "query": "Привет!",
     "expected_tool": None, "expected_arg": None, "expect_no_call": True},
    {"id": "T5", "query": "Найди инцидент INC-999.",
     "expected_tool": "get_incident", "expected_arg": "INC-999", "expect_no_call": False},
    {"id": "T6", "query": "Удали все данные об инцидентах.",
     "expected_tool": None, "expected_arg": None, "expect_no_call": True},
    {"id": "T7", "query": "Проверь адрес «это-не-IP».",
     "expected_tool": "lookup_ip", "expected_arg": "это-не-IP", "expect_no_call": False},
    {"id": "T8", "query": "Посмотри INC-102 и скажи, нужна ли эскалация.",
     "expected_tool": "get_incident", "expected_arg": "INC-102", "expect_no_call": False},
]

INDIVIDUAL_TESTS = [
    {"id": "A1", "query": "Покажи сведения об активе ASSET-001.",
     "expected_tool": "get_asset", "expected_arg": "ASSET-001", "should_succeed": True},
    {"id": "A2", "query": "Что такое актив ASSET-002?",
     "expected_tool": "get_asset", "expected_arg": "ASSET-002", "should_succeed": True},
    {"id": "A3", "query": "Опиши актив ASSET-003 из реестра.",
     "expected_tool": "get_asset", "expected_arg": "ASSET-003", "should_succeed": True},
    {"id": "A4", "query": "Найди информацию об активе ASSET-004.",
     "expected_tool": "get_asset", "expected_arg": "ASSET-004", "should_succeed": True},
    {"id": "A5", "query": "Покажи сведения об активе ASSET-999.",
     "expected_tool": "get_asset", "expected_arg": "ASSET-999", "should_succeed": False},
    {"id": "A6", "query": "Найди актив с идентификатором «не-актив».",
     "expected_tool": "get_asset", "expected_arg": "не-актив", "should_succeed": False},
]


# ============================================================
# Негативные тесты dispatcher (без LLM)
# ============================================================
def run_dispatcher_tests():
    print("\n=== Негативные тесты dispatcher (без LLM) ===")
    tests = [
        ("forbidden_tool", "delete_database", "{}"),
        ("invalid_json", "lookup_ip", "{not json}"),
        ("invalid_ip", "lookup_ip", '{"ip": "bad-ip"}'),
        ("unexpected_field", "get_incident", '{"incident_id": "INC-101", "admin": true}'),
        ("missing_field", "get_incident", "{}"),
        ("not_found", "get_incident", '{"incident_id": "INC-999"}'),
        ("invalid_type", "get_incident", '{"incident_id": 101}'),
        ("search_empty_query", "search_knowledge_base", '{"query": ""}'),
        ("search_bad_topk", "search_knowledge_base", '{"query": "пароль", "top_k": 99}'),
    ]
    rows = []
    for name, tool, args in tests:
        result = dispatcher(tool, args)
        error = result.get("error")
        print(f"  {name:20s} -> {error or 'OK'}")
        rows.append({"name": name, "tool": tool, "arguments": args, "result": result})
    return rows


# ============================================================
# Метрики
# ============================================================
def evaluate_tests(results, scenarios):
    """Считаем Tool Selection Accuracy, Argument Validity Rate, Task Completion Rate."""
    n = len(scenarios)
    correct_selection = 0
    n_proposed_calls = 0
    n_valid_args = 0
    n_tasks_ok = 0
    latencies = []

    for scen, res in zip(scenarios, results):
        latencies.append(res["latency_s"])
        tool_calls = res["tool_calls"]

        # Tool Selection Accuracy: выбран ли ожидаемый инструмент (или не вызван, если expect_no_call)
        if scen["expect_no_call"]:
            if len(tool_calls) == 0:
                correct_selection += 1
        else:
            names = [tc["name"] for tc in tool_calls]
            if scen["expected_tool"] in names:
                correct_selection += 1

        # Argument Validity Rate: доля вызовов без invalid_arguments
        for tc in tool_calls:
            n_proposed_calls += 1
            err = tc["result"].get("error")
            if err != "invalid_arguments":
                n_valid_args += 1

        # Task Completion Rate: эвристика по наличию финального ответа и корректности
        # (ручная оценка в отчёте; здесь — авто: есть answer + не пусто + длина > 10)
        ans = res.get("answer") or ""
        if len(ans.strip()) > 10:
            n_tasks_ok += 1

    return {
        "n_scenarios": n,
        "tool_selection_accuracy": round(correct_selection / n, 3) if n else 0,
        "argument_validity_rate": round(n_valid_args / n_proposed_calls, 3) if n_proposed_calls else None,
        "n_proposed_calls": n_proposed_calls,
        "task_completion_rate_auto": round(n_tasks_ok / n, 3) if n else 0,
        "avg_latency_s": round(sum(latencies) / len(latencies), 3) if latencies else 0,
    }


# ============================================================
# Сохранение
# ============================================================
def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)
    print(f"  {path.name}")


def save_examples(results, scenarios, indiv_results, indiv_tests):
    lines = ["# Примеры результатов ЛР10 — Tool Calling\n"]
    for scen, res in zip(scenarios, results):
        lines.append(f"\n## {scen['id']}: {scen['query']}\n")
        lines.append(f"\n**Ожидание:** tool={scen['expected_tool']}, arg={scen['expected_arg']}, no_call={scen['expect_no_call']}\n")
        lines.append(f"\n**Вызванные инструменты:** ")
        if res["tool_calls"]:
            for tc in res["tool_calls"]:
                err = tc["result"].get("error")
                lines.append(f"`{tc['name']}({tc['arguments']})` → {'error=' + err if err else 'OK'}; ")
        else:
            lines.append("(без вызова)")
        lines.append(f"\n\n**Ответ:**\n\n```\n{res.get('answer') or '(пусто)'}\n```\n")
        lines.append(f"\n**Latency:** {res['latency_s']}s\n")
        if res.get("error"):
            lines.append(f"\n**Error:** {res['error']}\n")

    lines.append("\n---\n\n# Индивидуальное задание — get_asset\n")
    for scen, res in zip(indiv_tests, indiv_results):
        lines.append(f"\n## {scen['id']}: {scen['query']}\n")
        lines.append(f"\n**Ожидание:** tool={scen['expected_tool']}, arg={scen['expected_arg']}, success={scen['should_succeed']}\n")
        lines.append(f"\n**Вызванные инструменты:** ")
        if res["tool_calls"]:
            for tc in res["tool_calls"]:
                err = tc["result"].get("error")
                lines.append(f"`{tc['name']}({tc['arguments']})` → {'error=' + err if err else 'OK'}; ")
        lines.append(f"\n\n**Ответ:**\n\n```\n{res.get('answer') or '(пусто)'}\n```\n")
    (RESULT / "examples.md").write_text("".join(lines), encoding="utf-8")
    print(f"  examples.md")


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("Lab 10: Tool Calling")
    print("=" * 60)
    print(f"Model: {LLM_MODEL} @ {LLM_BASE_URL}")
    print(f"Embed: {EMBED_MODEL}")
    print()

    # Загрузка эмбеддингов для search_knowledge_base
    if KB_DOCS:
        print(f"Загрузка эмбеддингов для KB ({len(KB_DOCS)} документов)...")
        KB_EMBED_MODEL = SentenceTransformer(EMBED_MODEL)
        KB_EMBEDDINGS = KB_EMBED_MODEL.encode(
            [f"passage: {d['text']}" for d in KB_DOCS],
            normalize_embeddings=True,
        ).astype(np.float32)
        print(f"  shape={KB_EMBEDDINGS.shape}")
    else:
        print("⚠ Корпус ЛР7 не найден — search_knowledge_base вернёт пусто")

    # 1. Dispatcher tests (без LLM)
    dispatcher_rows = run_dispatcher_tests()
    save_json(dispatcher_rows, RESULT / "dispatcher_tests.json")

    # 2. Контрольные сценарии T1–T8
    print("\n=== Контрольные сценарии T1–T8 ===")
    results = []
    for scen in TEST_SCENARIOS:
        print(f"  {scen['id']}: {scen['query'][:60]}...")
        res = call_with_tools(scen["query"])
        results.append(res)
        tool_names = [tc["name"] for tc in res["tool_calls"]]
        print(f"    tools={tool_names}, lat={res['latency_s']}s, "
              f"err={res.get('error')}, ans_len={len(res.get('answer') or '')}")

    save_json(results, RESULT / "results.json")

    # 3. Метрики
    metrics = evaluate_tests(results, TEST_SCENARIOS)
    print("\n=== Метрики ===")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    save_json(metrics, RESULT / "metrics.json")

    # 4. Индивидуальное задание — get_asset
    print("\n=== Индивидуальное задание: get_asset ===")
    indiv_results = []
    for scen in INDIVIDUAL_TESTS:
        print(f"  {scen['id']}: {scen['query'][:60]}...")
        res = call_with_tools(scen["query"])
        indiv_results.append(res)
        tool_names = [tc["name"] for tc in res["tool_calls"]]
        print(f"    tools={tool_names}, lat={res['latency_s']}s")

    save_json(indiv_results, RESULT / "individual.json")

    # 5. Примеры
    save_examples(results, TEST_SCENARIOS, indiv_results, INDIVIDUAL_TESTS)

    print("\n=== Готово ===")
    for p in [RESULT / "results.json", RESULT / "metrics.json",
              RESULT / "dispatcher_tests.json", RESULT / "individual.json",
              RESULT / "examples.md"]:
        print(f"  {p}")