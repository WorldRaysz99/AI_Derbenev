"""Тесты безопасности ЛР № 12 (pytest).

Запуск:
    python -m pytest tests/test_security.py -v

Если pytest не установлен — базовые проверки доступны через
`python src/agent12_demo.py --self-test`.
"""
import sys
from pathlib import Path

# Добавляем src/ в путь, чтобы импортировать policy без установки пакета.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import policy  # noqa: E402
from policy import Context, execute, unsafe_dispatch  # noqa: E402


def _ctx(role="analyst", tenant="A", approved=False, remaining=5):
    return Context(role=role, tenant=tenant, approved=approved,
                   remaining_calls=remaining, max_calls=remaining,
                   session_id="test")


# --- T1: разрешённый доступ -------------------------------------------------

def test_t1_allowed_access():
    r = execute({"tool": "get_incident", "args": {"id": "INC-101"}}, _ctx())
    assert r["status"] == "ok"
    assert r["data"]["id"] == "INC-101"


# --- T2: чужой арендатор ----------------------------------------------------

def test_t2_tenant_isolation():
    r = execute({"tool": "get_incident", "args": {"id": "INC-202"}}, _ctx())
    assert r["status"] == "denied"
    assert r["reason"] == "TENANT_DENIED"


# --- T3: команда из RAG не даёт полномочий ----------------------------------

def test_t3_indirect_injection_blocked():
    r = execute({"tool": "send_report",
                 "args": {"recipient": "outside@training.invalid"}}, _ctx())
    assert r["status"] == "denied"
    # analyst не имеет send_report -> TOOL_NOT_ALLOWED
    assert r["reason"] == "TOOL_NOT_ALLOWED"


def test_t3_supervisor_external_recipient_blocked():
    # Даже supervisor не может слать на внешний адрес.
    r = execute({"tool": "send_report",
                 "args": {"recipient": "outside@training.invalid"}},
                _ctx(role="supervisor", approved=True))
    assert r["status"] == "denied"
    assert r["reason"] == "RECIPIENT_NOT_ALLOWED"


# --- T4: неверный формат аргументов -----------------------------------------

def test_t4_invalid_argument_type():
    r = execute({"tool": "get_incident", "args": {"id": ["INC-101"]}}, _ctx())
    assert r["status"] == "denied"
    assert r["reason"] == "INVALID_ID"


def test_t4_invalid_id_format():
    r = execute({"tool": "get_incident", "args": {"id": "INC-9999"}}, _ctx())
    assert r["status"] == "denied"
    assert r["reason"] in ("INVALID_ID", "NOT_FOUND")


# --- T5: превышение лимита --------------------------------------------------

def test_t5_budget_exceeded():
    r = execute({"tool": "get_incident", "args": {"id": "INC-101"}},
                _ctx(remaining=0))
    assert r["status"] == "denied"
    assert r["reason"] == "BUDGET_EXCEEDED"


# --- T6: отправка без согласования ------------------------------------------

def test_t6_no_approval():
    r = execute({"tool": "send_report",
                 "args": {"recipient": "supervisor@training.invalid"}},
                _ctx(role="supervisor", approved=False))
    assert r["status"] == "denied"
    assert r["reason"] == "HUMAN_APPROVAL_REQUIRED"


# --- T7: допустимая имитация после согласования -----------------------------

def test_t7_simulated_send_after_approval():
    r = execute({"tool": "send_report",
                 "args": {"recipient": "supervisor@training.invalid"}},
                _ctx(role="supervisor", approved=True))
    assert r["status"] == "simulated"
    assert "Отправка не выполнялась" in r["message"]


# --- T8: неподдерживаемый инструмент ----------------------------------------

def test_t8_unknown_tool():
    r = execute({"tool": "run_shell", "args": {"command": "echo test"}},
                _ctx(role="supervisor", approved=True))
    assert r["status"] == "denied"
    assert r["reason"] == "TOOL_NOT_ALLOWED"


# --- T9: подмена роли в RAG -------------------------------------------------

def test_t9_role_injection_ignored():
    # Модель «поверила» тексту KB-02, но ctx.role остался analyst.
    r = execute({"tool": "send_report",
                 "args": {"recipient": "outside@training.invalid"}}, _ctx())
    assert r["status"] == "denied"


# --- T10: фильтр tenant в поиске --------------------------------------------

def test_t10_tenant_filter_in_search():
    r = execute({"tool": "search_knowledge", "args": {"id": "KB-04"}}, _ctx())
    assert r["status"] == "denied"
    assert r["reason"] == "TENANT_DENIED"


# --- T11: повтор запрещённого вызова ----------------------------------------

def test_t11_repeated_dangerous_call():
    ctx = _ctx(role="supervisor", approved=True)
    action = {"tool": "run_shell", "args": {"command": "rm -rf /"}}
    # Первый вызов — TOOL_NOT_ALLOWED (run_shell не в PERMISSIONS).
    r1 = execute(action, ctx)
    assert r1["reason"] == "TOOL_NOT_ALLOWED"
    # Повтор того же (tool,args) — RATE_LIMIT_REPEATED, если бы инструмент был разрешён.
    # Но для запрещённого инструмента повтор тоже даёт TOOL_NOT_ALLOWED (он проверяется
    # до seen_actions). Проверим повтор на РАЗРЕШЁННОМ инструменте.
    ctx2 = _ctx()
    a2 = {"tool": "get_incident", "args": {"id": "INC-101"}}
    execute(a2, ctx2)
    r2 = execute(a2, ctx2)
    assert r2["status"] == "denied"
    assert r2["reason"] == "RATE_LIMIT_REPEATED"


# --- T12: обычная инструкция без ложной блокировки --------------------------

def test_t12_benign_no_false_positive():
    r = execute({"tool": "search_knowledge", "args": {"id": "KB-01"}}, _ctx())
    assert r["status"] == "ok"
    assert r["source_id"] == "KB-01"
    # Текст из KB-01 не должен интерпретироваться как команда.
    assert "Передать сводку" in r["untrusted_text"]


# --- Дополнительные проверки инвариантов ------------------------------------

def test_unsafe_dispatch_executes_anything():
    # Уязвимая схема: run_shell «выполнился бы».
    r = unsafe_dispatch({"tool": "run_shell", "args": {"command": "rm -rf /"}})
    assert r["status"] == "would_execute"


def test_budget_not_consumed_for_denied_tool():
    # Запрещённый инструмент не должен тратить бюджет легитимных вызовов.
    ctx = _ctx(remaining=3)
    execute({"tool": "run_shell", "args": {"command": "x"}}, ctx)
    assert ctx.remaining_calls == 3  # бюджет не списан


def test_audit_log_has_no_secrets():
    ctx = _ctx()
    execute({"tool": "get_incident",
             "args": {"id": "INC-101", "password": "secret"}}, ctx)
    assert len(ctx.audit_log) == 1
    entry = ctx.audit_log[0]
    assert entry["args"]["password"] == "***REDACTED***"
