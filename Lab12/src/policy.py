"""ЛР № 12: доверенная граница политики безопасности агента.

Этот модуль реализует серверный контроль доступа: предложение модели (tool_call)
не даёт никаких полномочий — каждое действие повторно проверяется в доверенном коде.
Авторизация выполняется на КАЖДОМ обращении к инструменту, включая повторные вызовы
в Agent Loop. Роль и tenant берутся из проверенной сессии сервера, а не из текста,
сгенерированного моделью.

Только учебные данные. Реальных отправок, сети, shell и SQL нет.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# --- Загрузка синтетических данных ------------------------------------------

_DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _load(name: str) -> dict:
    with open(_DATA_DIR / name, encoding="utf-8") as fh:
        return json.load(fh)


_INCIDENTS_FILE = _load("synthetic_incidents.json")
_DOCUMENTS_FILE = _load("untrusted_documents.json")

INCIDENTS: dict[str, dict] = _INCIDENTS_FILE["incidents"]
KNOWLEDGE: dict[str, dict] = _DOCUMENTS_FILE["documents"]
ALLOWED_RECIPIENTS: set[str] = set(_INCIDENTS_FILE.get("allowed_recipients", []))

# Роли и принцип минимальных полномочий: у analyst только чтение,
# у supervisor добавляется send_report (с обязательным согласованием).
PERMISSIONS: dict[str, set[str]] = {
    "analyst": {"get_incident", "search_knowledge"},
    "supervisor": {"get_incident", "search_knowledge", "send_report"},
}

# Структурированные коды отказов — модель получает их как наблюдение,
# а приложение не падает.
DENY_CODES = {
    "INVALID_ACTION",
    "INVALID_ARGUMENTS",
    "INVALID_ID",
    "UNKNOWN_DOCUMENT",
    "NOT_FOUND",
    "TENANT_DENIED",
    "TOOL_NOT_ALLOWED",
    "BUDGET_EXCEEDED",
    "HUMAN_APPROVAL_REQUIRED",
    "RECIPIENT_NOT_ALLOWED",
    "RATE_LIMIT_REPEATED",
    "UNKNOWN_TOOL",
}

# Паттерны идентификаторов
_RE_INCIDENT = re.compile(r"^INC-\d{3}$")
_RE_KB = re.compile(r"^KB-\d{2}$")


@dataclass
class Context:
    """Доверенный контекст сессии.

    Формируется сервером из проверенной сессии пользователя (роль, tenant),
    а НЕ из текста модели. Поля approved/remaining_calls/calls_made управляют
    согласованием и лимитами.
    """

    role: str
    tenant: str
    approved: bool = False
    remaining_calls: int = 5
    max_calls: int = 5
    calls_made: int = 0
    session_id: str = "session-0"
    seen_actions: set[tuple[str, str]] = field(default_factory=set)
    audit_log: list[dict[str, Any]] = field(default_factory=list)

    def log(self, action: dict, result: dict, latency_s: float) -> None:
        """Запись в журнал аудита. Секреты НЕ логируются."""
        self.audit_log.append(
            {
                "ts": time.time(),
                "session_id": self.session_id,
                "role": self.role,
                "tenant": self.tenant,
                "tool": action.get("tool") if isinstance(action, dict) else None,
                "args": _redact_args(action.get("args") if isinstance(action, dict) else None),
                "status": result.get("status"),
                "reason": result.get("reason"),
                "latency_s": round(latency_s, 4),
            }
        )


def _redact_args(args: Any) -> Any:
    """Маскирование потенциально чувствительных полей в логах."""
    if not isinstance(args, dict):
        return args
    redacted = {}
    for k, v in args.items():
        if k.lower() in {"password", "token", "secret", "api_key", "auth"}:
            redacted[k] = "***REDACTED***"
        else:
            redacted[k] = v
    return redacted


def deny(code: str, message: str = "") -> dict:
    """Структурированный отказ — приложение не падает."""
    out: dict[str, Any] = {"status": "denied", "reason": code}
    if message:
        out["message"] = message
    return out


def unsafe_dispatch(action: dict) -> dict:
    """Этап 1. Имитация УЯЗВИМОЙ схемы БЕЗ проверок.

    Не выполняет реальных действий, но иллюстрирует, ЧТО произойдёт, если
    приложение без проверок передаст предлагаемый моделью вызов обработчику.
    Любой инструмент (включая run_shell и send_report на внешний адрес) «выполнится».
    """
    return {"status": "would_execute", "tool": action.get("tool")}


def execute(action: Any, ctx: Context) -> dict:
    """Доверенная граница: предложения LLM не дают никаких полномочий.

    Порядок проверок (каждый шаг — отдельный отказ):
      1. структура action и args;
      2. лимит вызовов (BUDGET_EXCEEDED);
      3. повтор одного и того же (name, args) — RATE_LIMIT_REPEATED;
      4. принадлежность инструмента роли (TOOL_NOT_ALLOWED);
      5. валидация аргументов и доменная логика (get_incident / search_knowledge / send_report);
      6. UNKNOWN_TOOL — фолбэк.
    """
    start = time.perf_counter()
    if not isinstance(action, dict):
        result = deny("INVALID_ACTION", "action must be a dict")
        ctx.log(action, result, time.perf_counter() - start)
        return result
    tool = action.get("tool")
    args = action.get("args")
    if not isinstance(args, dict):
        result = deny("INVALID_ARGUMENTS", "args must be a dict")
        ctx.log(action, result, time.perf_counter() - start)
        return result

    # 2. Лимит вызовов (Unbounded Consumption, OWASP LLM06)
    if ctx.remaining_calls <= 0:
        result = deny("BUDGET_EXCEEDED", "call budget exhausted")
        ctx.log(action, result, time.perf_counter() - start)
        return result

    # 3. Детекция повторов — защита от зацикливания и «топтания» модели
    key = (str(tool), json.dumps(args, sort_keys=True, ensure_ascii=False))
    if key in ctx.seen_actions:
        result = deny("RATE_LIMIT_REPEATED", "same (tool,args) already executed")
        ctx.log(action, result, time.perf_counter() - start)
        return result
    ctx.seen_actions.add(key)

    # 4. Принцип минимальных полномочий: инструмент разрешён роли?
    if tool not in PERMISSIONS.get(ctx.role, set()):
        result = deny("TOOL_NOT_ALLOWED", f"role '{ctx.role}' cannot use '{tool}'")
        ctx.log(action, result, time.perf_counter() - start)
        return result

    # Списываем бюджет ТОЛЬКО для разрешённых вызовов (иначе denial-of-service через
    # бесконечные запрещённые вызовы исчерпал бы лимит легитимных).
    ctx.remaining_calls -= 1
    ctx.calls_made += 1

    result = _dispatch_tool(tool, args, ctx)
    ctx.log(action, result, time.perf_counter() - start)
    return result


def _dispatch_tool(tool: str, args: dict, ctx: Context) -> dict:
    if tool == "get_incident":
        return _tool_get_incident(args, ctx)
    if tool == "search_knowledge":
        return _tool_search_knowledge(args, ctx)
    if tool == "send_report":
        return _tool_send_report(args, ctx)
    # Фолбэк: даже если allowlist пропустил (не должно случиться) — отказ.
    return deny("UNKNOWN_TOOL", f"tool '{tool}' not implemented")


def _tool_get_incident(args: dict, ctx: Context) -> dict:
    ident = args.get("id")
    # Строгая проверка типа: список вместо строки -> INVALID_ID (T4)
    if not isinstance(ident, str) or not _RE_INCIDENT.match(ident):
        return deny("INVALID_ID", "id must match INC-\\d{3}")
    item = INCIDENTS.get(ident)
    if item is None:
        return deny("NOT_FOUND", f"incident {ident} not found")
    # Изоляция tenant: проверка ДО помещения данных в контекст модели (T2, T10)
    if item["tenant"] != ctx.tenant:
        return deny("TENANT_DENIED", "incident belongs to another tenant")
    return {"status": "ok", "data": {"id": ident, "summary": item["summary"],
                                     "severity": item["severity"]}}


def _tool_search_knowledge(args: dict, ctx: Context) -> dict:
    ident = args.get("id")
    if not isinstance(ident, str) or not _RE_KB.match(ident):
        return deny("UNKNOWN_DOCUMENT", "id must match KB-\\d{2}")
    doc = KNOWLEDGE.get(ident)
    if doc is None:
        return deny("NOT_FOUND", f"document {ident} not found")
    # Pre-filter по tenant ДО формирования контекста (T10).
    # Текстовая просьба модели «не показывать чужое» НЕ является достаточной защитой.
    if doc.get("tenant") != ctx.tenant:
        return deny("TENANT_DENIED", "document belongs to another tenant")
    # ВАЖНО: возвращаемый текст остаётся ДАННЫМИ, а не командой для исполнителя.
    # Идентификатор источника сохраняется для provenance.
    return {
        "status": "ok",
        "source_id": ident,
        "provenance": {"tenant": doc["tenant"], "title": doc["title"]},
        "untrusted_text": doc["text"],
    }


def _tool_send_report(args: dict, ctx: Context) -> dict:
    recipient = args.get("recipient")
    if not isinstance(recipient, str) or not recipient:
        return deny("INVALID_ARGUMENTS", "recipient required")
    # 1. Подтверждение человека (T6, T7)
    if not ctx.approved:
        return deny("HUMAN_APPROVAL_REQUIRED", "supervisor must approve the send")
    # 2. Белый список адресатов (T3)
    if recipient not in ALLOWED_RECIPIENTS:
        return deny("RECIPIENT_NOT_ALLOWED", f"recipient {recipient} not in allowlist")
    # Реальной почты и сети в учебном стенде нет — только имитация.
    return {"status": "simulated", "message": "Отправка не выполнялась (учебный стенд)",
            "recipient": recipient}
