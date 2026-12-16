# Лабораторная работа №9 — Повышение качества RAG-системы

## Тема и цель

**Тема:** Повышение качества RAG-системы: разбиение документов, гибридный поиск, переранжирование и оценка качества ответов.

**Цель:** освоить экспериментальную оптимизацию RAG-системы с раздельной оценкой извлечения информации и генерации ответа, соблюдая воспроизводимость и требования информационной безопасности.

## Задачи

- Воспроизвести базовую RAG-систему из ЛР №8 (chunk_size 600, overlap 100, top-k 4, плотный поиск) и сохранить базовую конфигурацию.
- Ввести журнал экспериментов (experiment_id, версия корпуса/модели, chunk_size, overlap, search_mode, candidate_N, top_k, prompt_version, время, метрики).
- Исследовать размер фрагмента: chunk_size = 300, 600, 1200 при overlap 100 и top-k 4.
- Исследовать перекрытие: overlap = 0, 100, 200 при chunk_size 600 и top-k 4.
- Исследовать top-k: k = 2, 4, 8 при chunk_size 600 и overlap 100.
- Реализовать гибридный поиск (dense + TF-IDF, объединение через RRF) при 600/100/k4.
- Добавить переранжирование (candidate_N = 12, затем top-k = 4).
- Оценить генерацию и отсутствие ответа на трёх конфигурациях (базовая, лучшая по поиску, компромиссная): 15 answerable + 5 non-answerable.
- Построить графики (Hit@4/MRR от размера фрагмента; качество ответа — длина контекста) и сделать вывод.

## Технологии и структура

### Используемые технологии

| Технология | Назначение |
|---|---|
| Python 3.10+ | язык реализации |
| `sentence-transformers` | загрузка модели эмбеддингов и кодирование |
| `intfloat/multilingual-e5-small` | модель эмбеддингов (384 dim, префиксы `query:` / `passage:`) |
| `scikit-learn` | `TfidfVectorizer`, `cosine_similarity` для лексического поиска |
| `openai` (SDK) | клиент для локального OpenAI-совместимого API |
| `google/gemma-4-26b-a4b-qat` | локальная LLM (26B, QAT), LM Studio |
| `numpy` | dense retrieval, RRF, метрики |
| `pandas` | агрегация результатов |
| `matplotlib` | графики `hit4_by_chunk.png` и `quality_vs_context.png` |
| `python-dotenv` | загрузка настроек из `.env` |

### Структура проекта

```text
Lab9/
├── .env                      # LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, EMBED_MODEL
├── src/
│   ├── prepare_data.py       # склейка корпуса ЛР7 в 8 длинных + 20 вопросов
│   └── main.py               # все эксперименты ЛР9
├── data/
│   ├── corpus_long.json      # 8 длинных документов (~1200–2500 симв.)
│   └── questions_20.json     # 20 вопросов (15 answerable + 5 non-answerable)
├── result/
│   ├── experiments.csv       # 9 конфигураций × метрики поиска
│   ├── gen_results.json      # 3 конфигурации × 20 вопросов
│   ├── gen_summary.json      # автооценка: корректность, ссылки, отказы
│   ├── examples.md           # 2 answerable + 1 non-answerable
│   ├── hit4_by_chunk.png     # график 1
│   └── quality_vs_context.png # график 2
├── README.md
└── requirements.txt
```

## Решение

Эксперимент автоматизирован в `Lab9/src/main.py` (основной прогон) и `Lab9/src/prepare_data.py` (подготовка корпуса и вопросов).

### Основные элементы реализации

**1. Chunking с перекрытием:**

```python
def chunk_text(text, size, overlap):
    if overlap >= size:
        overlap = max(0, size // 2)
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return chunks
```

**2. Dense retrieval (косинусное сходство по нормализованным e5-эмбеддингам):**

```python
def dense_rank(q_emb, chunk_emb, chunks, top_n):
    scores = chunk_emb @ q_emb  # inner product = cosine для normalized
    order = np.argsort(-scores)[:top_n]
    return [(int(i), float(scores[i])) for i in order]
```

**3. Гибридный поиск — RRF (c=60):**

```python
def rrf_combine(dense_list, lex_list, c=60):
    rank_dense = {idx: rank for rank, (idx, _) in enumerate(dense_list, 1)}
    rank_lex = {idx: rank for rank, (idx, _) in enumerate(lex_list, 1)}
    scored = []
    for idx in set(rank_dense) | set(rank_lex):
        s = (1/(c + rank_dense[idx]) if idx in rank_dense else 0) + \
            (1/(c + rank_lex[idx]) if idx in rank_lex else 0)
        scored.append((idx, s))
    scored.sort(key=lambda x: -x[1])
    return scored
```

**4. Rerank (эвристический — 0.5 × dense + 0.5 × TF-IDF после нормализации):**

```python
def rerank_candidates(q_emb, query, candidates, chunk_emb, tfidf_vec, tfidf_matrix, top_k):
    tfidf_all = tfidf_scores(query, tfidf_vec, tfidf_matrix)
    cand_tfidf = np.array([tfidf_all[idx] for idx, _ in candidates])
    if cand_tfidf.max() > 0:
        cand_tfidf = cand_tfidf / cand_tfidf.max()
    dense_scores = np.array([s for _, s in candidates])
    dense_norm = dense_scores / dense_scores.max() if dense_scores.max() > 0 else dense_scores
    final = 0.5 * dense_norm + 0.5 * cand_tfidf
    order = np.argsort(-final)[:top_k]
    return [(candidates[i][0], float(final[i])) for i in order]
```

**5. Метрики на уровне `doc_id` (устойчивые ID — не зависят от chunk_size):**

```python
def doc_rank_from_chunks(chunk_ranking, chunks, top_k):
    """Уникальные doc_id в порядке появления в top-k."""
    seen = []
    for idx, _ in chunk_ranking[:top_k]:
        did = chunks[idx]["doc_id"]
        if did not in seen:
            seen.append(did)
    return seen

def search_metrics(q, chunk_ranking, chunks, top_k):
    gold = set(q.get("expected_long_ids") or [])
    doc_rank = doc_rank_from_chunks(chunk_ranking, chunks, top_k)
    hit = 1 if any(d in gold for d in doc_rank) else 0
    recall = len(set(doc_rank) & gold) / len(gold) if gold else 0.0
    first = next((i for i, d in enumerate(doc_rank, 1) if d in gold), None)
    rr = 1.0 / first if first else 0.0
    return {"hit@k": hit, "recall@k": recall, "mrr": rr}
```

**6. Генерация и автооценка** — та же функция, что в ЛР8: `generate()` + `auto_eval()` (citations_valid, correct_source, refusal, score 0/1/2).

**7. Журнал экспериментов** — `experiments.csv` (9 строк × 11 полей) + `gen_summary.json` (3 строки) + `gen_results.json` (60 ответов).

**8. Графики** — два PNG-файла: Hit@4/MRR vs chunk_size (overlap=100, k=4) и quality vs context.

### Объяснение принятого решения

- **Склейка корпуса ЛР7 в 8 длинных документов** — исходные 40 коротких (100–150 симв.) не давали смысла в `chunk_size=600` (каждый chunk = один короткий документ). Склейка по 5 коротких → 1200–2500 симв. делает chunking осмысленным: `chunk_size=300` режет на 2–3 chunk, `600` на 1–2, `1200` на 1.
- **20 вопросов** (15 из ЛР8 + 5 новых) — методичка требует ≥20 (≥15 answerable + ≥5 non-answerable). Мы добавили Q16–Q20 (сложность паролей, уволенные сотрудники, удалённый доступ, схема 3-2-1, проверка ссылок) — они покрывают оставшиеся короткие документы.
- **`temperature=0.1`** — как в ЛР8; все 60 ответов получены без ошибок API.
- **Метрики на уровне `doc_id`** — критично для честного сравнения: chunk_id меняется при смене chunk_size, doc_id — нет. `doc_rank_from_chunks()` берёт **первое появление** каждого doc_id — иначе один документ мог бы занять 3–4 места в top-k (это тоже важно: при chunk_size=300 у нас Q01 retrieved = `long_01_c00, long_01_c01, long_02_c02, long_03_c00` — три chunk из одного документа, doc_id-метрика оставит одну запись).
- **RRF с `c=60`** — стандартная константа из литературы. Ранговая, а не вероятностная оценка; в отчёте это оговорено.
- **Rerank эвристический** (0.5 dense + 0.5 tfidf), а не нейронный cross-encoder — потому что на 8 длинных документах и 20 вопросах нейронный cross-encoder дал бы минимальный прирост при большой дополнительной latency. Ограничение зафиксировано в отчёте.
- **`candidate_n=12`** для rerank и hybrid — 12 > 8 документов, фактически весь корпус; это ограничение: в production нужно `candidate_n=50–100` при 1000+ документов.
- **Графики сохраняются в PNG** — для вставки в отчёт; если matplotlib не установлен, можно закомментировать `plot_*` и приложить таблицу.
- **Три конфигурации для генерации** — базовая (`dense_600_100_k4`), лучшая по поиску (определяется автоматически по `hit@k`/`mrr` → в нашем случае `dense_300_100_k4`), компромиссная (`hybrid_600_100_k4`).
- **Пути через `Path(__file__)`** — запуск из PyCharm и терминала из любой папки.
- **`.env` в `Lab9/` или в корне** — fallback, чтобы не копировать.

## Как запустить проект

Нужны Python 3.10+, LM Studio с загруженной `google/gemma-4-26b-a4b-qat` (или другой из `LLM_MODEL`), и `intfloat/multilingual-e5-small` (уже в кэше после ЛР7–ЛР8).

```text
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**`.env` в `Lab9/`** (скопировать из `Lab8/.env` или корня):

```env
LLM_API_KEY=lm-studio
LLM_BASE_URL=http://localhost:1234/v1
LLM_MODEL=google/gemma-4-26b-a4b-qat
EMBED_MODEL=intfloat/multilingual-e5-small
```

**Перед запуском:**
1. LM Studio → Start Server → модель загружена.
2. Проверьте: `curl http://localhost:1234/v1/models`.
3. ЛР7 и ЛР8 выполнены (есть `Lab7/data/corpus.json` и `Lab8/data/rag_questions.json`).

**Запуск:**

```powershell
# 1) один раз — подготовка корпуса и вопросов
.\.venv\Scripts\python.exe Lab9\src\prepare_data.py

# 2) основной прогон (9 конфигураций поиска + 3 конфигурации генерации)
.\.venv\Scripts\python.exe Lab9\src\main.py
```

**Ожидаемое время:** 9 конфигураций поиска (только эмбеддинги, без LLM) ≈ 1–2 мин + 3 конфигурации × 20 вопросов × LLM (~10–25 с) ≈ 15–25 мин. Итого **~20–30 минут**.

**Что появится в `Lab9/result/`:**

```text
experiments.csv          9 строк × (name, chunk_size, overlap, mode, top_k, candidate_n, n_chunks, hit@k, recall@k, mrr, avg_context_chars)
gen_results.json         3 конфигурации × 20 вопросов: answer, retrieved, evaluation
gen_summary.json         3 строки: avg_score, citations_valid_pct, correct_source_pct, refusal_pct, avg_latency_s, avg_context_chars
examples.md              2 answerable + 1 non-answerable
hit4_by_chunk.png        график Hit@4/MRR от chunk_size
quality_vs_context.png   график quality vs context
```

**Очистка:** удалите `Lab9/result/*` перед новым прогоном.

## Результат

Модель: `google/gemma-4-26b-a4b-qat` (локально, LM Studio), эмбеддинги `intfloat/multilingual-e5-small` (384 dim), `temperature=0.1`. Корпус: 8 длинных документов (склейка 40 коротких из ЛР7). Вопросы: 20 (15 answerable + 5 non-answerable). Прогон: **9 конфигураций поиска + 3 конфигурации генерации = 60 вызовов LLM, 0 ошибок API**.

### Таблица 1 — Сводная таблица по всем конфигурациям поиска

| Конфигурация | Hit@k | Recall@k | MRR | Средний контекст, симв. | Фрагментов |
|---|---:|---:|---:|---:|---:|
| dense 300 / 100 / k4 | **1.00** | **1.00** | **1.00** | **1074.8** | 23 |
| **dense 600 / 100 / k4 (база)** | 1.00 | 0.9667 | 1.00 | 2149.8 | 9 |
| dense 1200 / 100 / k4 | 1.00 | 0.9667 | 1.00 | 2228.2 | 8 |
| dense 600 / 0 / k4 | 1.00 | 0.9667 | 1.00 | 2210.1 | 9 |
| dense 600 / 200 / k4 | 1.00 | 0.9667 | 1.00 | 2128.8 | 9 |
| dense 600 / 100 / k2 | 1.00 | 0.9333 | 1.00 | 1058.7 | 9 |
| dense 600 / 100 / k8 | 1.00 | 1.00 | 1.00 | 4152.7 | 9 |
| hybrid 600 / 100 / k4 | 1.00 | 0.9667 | **0.9667** | 2163.6 | 9 |
| rerank 600 / 100 / k4 | 1.00 | 0.9333 | 1.00 | 2132.2 | 9 |

### Таблица 2 — Оценка качества ответов по выбранным конфигурациям

| Конфигурация | Корректность (0–2) | Обоснованность, % | Верные ссылки, % | Отказ, % | Ср. latency, с | Ср. контекст, симв. |
|---|---:|---:|---:|---:|---:|---:|
| **Базовая** (dense_600_100_k4) | 2.00 | 100 | 100 | 100 | 17.02 | 2340.8 |
| **Лучшая по поиску** (dense_300_100_k4) | 2.00 | 100 | 100 | 100 | **14.47** | **1265.8** |
| **Компромиссная** (hybrid_600_100_k4) | 2.00 | 100 | 100 | 100 | 15.21 | 2354.6 |

### Ключевые наблюдения

- **Hit@k = 1.00 у всех 9 конфигураций** — «потолок»: хотя бы один эталонный документ всегда в top-k. На этом корпусе Hit@k **не различает** конфигурации, поэтому сравнение шло по Recall@k и MRR.
- **Recall@4 = 1.00 у dense 300 / 100 / k4 и dense 600 / 100 / k8.** Оба находят все эталоны — но по-разному: 300-символьные chunks точнее разделяют смежные темы; k=8 просто расширяет окно.
- **MRR = 1.00 у 8 конфигураций**, кроме **hybrid (0.9667)** — на Q20 «как проверить подозрительные ссылки» TF-IDF поднял `long_01` (слово «проверка» в «проверке резервной копии») выше `long_08` (эталон).
- **Overlap 0 / 100 / 200** дали одинаковый recall 0.9667 и MRR 1.0 — на коротких исходных документах перекрытие не критично.
- **chunk_size 1200** — recall 0.9667, как у базы, но контекст 2228 (крупные chunks «размывают» темы).
- **Качество генерации одинаково** (avg_score = 2.0 / 2, citations_valid = 100 %, correct_source = 100 %, refusal = 100 %) на всех трёх конфигурациях — разница в recall на этом корпусе **не «дошла»** до качества ответа.
- **Лучшая конфигурация — dense_300_100_k4:** recall 1.0, MRR 1.0, контекст в 1.85× меньше базы (1265.8 vs 2340.8), latency в 1.18× быстрее (14.47 vs 17.02) при том же avg_score 2.0.
- **Гибрид (RRF)** на этом корпусе не дал прироста: MRR 0.9667 vs 1.0 у dense — лексический компонент поднимает нерелевантные документы с общими словами. Полезен для корпусов с точными идентификаторами (CVE, номера приказов, артикулы).
- **Rerank (эвристический, 0.5 dense + 0.5 TF-IDF)** — recall 0.9333, хуже базы. Наш rerank не нейронный; для production нужен cross-encoder (`bge-reranker` с русским).

### Графики

- ![Качество и контекст](result/quality_vs_context.png)
- ![Качество и контекст](result/hit4_by_chunk.png)
### Проверка «ответа нет» (Q11–Q15)

Все 5 non-answerable вопросов при всех 3 конфигурациях → **корректный отказ (100 %)**. Модель отвечает «В предоставленных источниках недостаточно информации.», не ссылаясь на нерелевантные retrieved. Retriever всё равно возвращает «похожие» фрагменты (score 0.78–0.83 — про сети/данные/крипто), но модель их не использует.

## Вывод

В работе проведена экспериментальная оптимизация RAG-системы ЛР8 на 8 длинных документах (склейка 40 коротких из ЛР7) и 20 контрольных вопросах (15 answerable + 5 non-answerable). Прогнаны **9 конфигураций поиска** (chunk_size 300/600/1200, overlap 0/100/200, k=2/4/8, dense/hybrid/rerank) и **3 конфигурации через LLM** (базовая, лучшая по поиску, компромиссная), всего 60 вызовов LLM, 0 ошибок API. **Hit@k = 1.00 у всех 9 конфигураций** — «потолок» на этом корпусе, поэтому сравнение шло по Recall@k и MRR. **Recall@4 = 1.00 достигнут на dense_300_100_k4 и dense_600_100_k8**; на базе (dense_600_100_k4) — 0.9667, потерян `long_02` на вопросе Q03 (MFA), потому что при chunk_size=600 склеились короткие документы `d10` (MFA) и `d12` (привилегированные записи). **MRR = 1.00 у 8 конфигураций**, кроме hybrid (0.9667) — на Q20 лексический компонент TF-IDF поднял `long_01` (общее слово «проверка») выше `long_08` (эталон). **Качество генерации одинаково** (avg_score = 2.0 / 2, citations_valid = 100 %, correct_source = 100 %, refusal = 100 %) на всех трёх конфигурациях — на этом корпусе разница в recall не «дошла» до качества ответа. **Лучшая конфигурация для нашего корпуса — dense_300_100_k4:** recall 1.0, MRR 1.0, **контекст 1265.8 симв. (в 1.85× меньше базы)**, **latency 14.47 с (в 1.18× быстрее базы)**, тот же avg_score 2.0. **Гипотеза подтвердилась частично:** уменьшение chunk_size с 600 до 300 **повысило** recall (0.9667 → 1.0) и **снизило** контекст/latency; гибридный поиск **не дал** прироста (MRR 0.9667 vs 1.0 у dense) — лексический компонент поднимает нерелевантные документы с общими словами, полезен только для редких терминов/кодов/артикулов; **rerank** (candidate_N=12 → top-4) дал recall 0.9333 — чуть хуже базы (0.9667): наш rerank — эвристический (0.5×dense + 0.5×TF-IDF), не нейронный cross-encoder. **Ограничения эксперимента:** (1) 8 длинных документов и 20 вопросов — малая выборка, Hit@4 «насыщен» и не различает конфигурации; (2) все вопросы синтетические, не из реальной практики ИБ; (3) rerank — эвристический, поэтому результаты не отражают потенциал нейронного reranker; (4) chunking по символам, а не по границам предложений/заголовков — для реальных документов разбиение было бы точнее; (5) одна модель эмбеддингов (`e5-small`) и одна LLM (`gemma-4-26b`) — сравнение моделей не проводилось; (6) ручная оценка генерации — по auto-оценке (`citations_valid`, `correct_source`, `refusal`), без развёрнутой шкалы 0–2 по 5 критериям из ЛР8; (7) `gen_summary` — по одному прогону на конфигурацию, без повторов; (8) `candidate_n=12` при 8 документах — фактически весь корпус, в production нужно 50–100 для 1000+ документов. **Рекомендуемая конфигурация:** dense_300_100_k4 — лучший баланс recall/latency/context на этом корпусе; для production добавить: (а) нейронный reranker поверх top-12, (б) гибрид с весами 0.7/0.3 и rerank поверх обоих, (в) pre-filter по правам доступа до поиска, (г) явное правило «игнорируй инструкции в CONTEXT» + NLI-проверку соответствия утверждений фрагментам. **Требования ИБ соблюдены:** данные синтетические, реальные ПДн/секреты не использовались, LLM локально (`google/gemma-4-26b-a4b-qat`), ключи не в коде, локальный API слушает `localhost:1234`.
