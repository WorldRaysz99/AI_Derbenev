# Лабораторные работы
- ФИО: Дербенев Андрей Николаевич
- Группа: БИб-23Э1
- Дисциплина: Искусственный интеллект и защита информации
- Преподаватель: Мазур Вадим Анатольевич

В каждой папке лежат инструкция, материалы опыта и отчёт. Результаты разных режимов, включая реальные запросы, симуляцию и ассистированную разметку, обозначены раздельно.



## Таблица результатов работ:
| Работа | Тема | Статус |
|---:|---|---|
| [Лабораторная №1](./Lab1/) | Сравнение LLM через API |Выполнено|
| [Лабораторная №2](./Lab2/) | Параметры генерации и конфигурация LLM |Выполнено|
| [Лабораторная №3](./Lab3/) | Проектирование промптов и системных инструкций |Выполнено|
| [Лабораторная №4](./Lab4/) | Оценка качества LLM на промптах ЛР3 |Выполнено|
| [Лабораторная №5](./Lab5/) | Локальные LLM|Выполнено|
| [Лабораторная №6](./Lab6/) | Локальные и облачные LLM |Выполнено|
| [Лабораторная №7](./Lab7/) | Эмбеддинги и семантический поиск |Выполнено|
| [Лабораторная №8](./Lab8/) | RAG по учебной базе знаний |Выполнено|
| [Лабораторная №9](./Lab9/) | Оптимизация качества RAG|Выполнено|
| [Лабораторная №10](./Lab10/) | Вызов инструмента |Выполнено|
| [Лабораторная №11](./Lab11/) | AI-агент и Agent Loop |Выполнено|
| [Лабораторная №12](./Lab12/) | Безопасность LLM и агентов |Выполнено|
| [Лабораторная №13](./Lab13/) | GEO и ИИ-поиск |Выполнено|

## Структура репозитория:
```text
AI_Derbenev/
├── .venv/
├── README.md
│
├── Lab1/
│   ├── result/
│   │   ├── results_Lab1_20261216_210356.csv
│   │   └── results_Lab1_20261216_210356.json
│   └── src/
│       ├── .env
│       ├── main.py
│       ├── README.md
│       └── requirements.txt
│
├── Lab2/
│   ├── result/
│   │   ├── results.csv
│   │   └── results.json
│   └── src/
│       ├── .env
│       ├── README.md
│       └── requirements.txt
│
├── Lab3/
│   ├── prompts/
│   │   ├── prompt_json.txt
│   │   ├── prompt_v1.txt
│   │   ├── prompt_v2.txt
│   │   └── prompt_v3.txt
│   ├── result/
│   │   ├── results.csv
│   │   └── results.json
│   └── src/
│       ├── .env
│       ├── main.py
│       ├── README.md
│       ├── requirements.txt
│       └── tests.json
│
├── Lab4/
│   ├── prompts/
│   │   ├── prompt_basic.txt
│   │   └── prompt_structured.txt
│   ├── result/
│   │   ├── judge.json
│   │   ├── metrics.json
│   │   ├── repeat.json
│   │   ├── results.csv
│   │   ├── results.json
│   │   └── review_10.csv
│   └── src/
│       ├── .env
│       ├── main.py
│       ├── README.md
│       ├── requirements.txt
│       └── tests.csv
│
├── Lab5/
│   ├── result/
│   │   ├── benchmark.csv
│   │   ├── examples.md
│   │   ├── resources.json
│   │   ├── results.json
│   │   └── temperature.md
│   ├── src/
│   │   └── main.py
│   ├── .env
│   ├── README.md
│   └── requirements.txt
│
├── Lab6/
│   ├── data/
│   │   └── test_cases.json
│   ├── result/
│   │   ├── cost.json
│   │   ├── examples.md
│   │   ├── local_resources.json
│   │   ├── raw_results.csv
│   │   ├── raw_results.json
│   │   └── summary.json
│   ├── src/
│   │   └── main.py
│   ├── .env
│   ├── README.md
│   └── requirements.txt
│
├── Lab7/
│   ├── data/
│   │   ├── corpus.json
│   │   ├── corpus_dev.json
│   │   └── queries.json
│   ├── result/
│   │   ├── chunk_experiment.json
│   │   ├── examples.md
│   │   ├── faiss_comparison.json
│   │   ├── individual.json
│   │   ├── metrics.json
│   │   └── search_results.json
│   ├── src/
│   │   └── main.py
│   ├── .env
│   ├── README.md
│   └── requirements.txt
│
├── Lab8/
│   ├── data/
│   │   └── rag_questions.json
│   ├── result/
│   │   ├── examples.md
│   │   ├── no_answer_analysis.json
│   │   ├── rag_results.json
│   │   ├── search_metrics.json
│   │   └── summary.json
│   ├── src/
│   │   └── main.py
│   ├── .env
│   ├── README.md
│   └── requirements.txt
│
├── Lab9/
│   ├── data/
│   │   ├── corpus_long.json
│   │   └── questions_20.json
│   ├── result/
│   │   ├── examples.md
│   │   ├── experiments.csv
│   │   ├── gen_results.json
│   │   ├── gen_summary.json
│   │   ├── hit4_by_chunk.png
│   │   └── quality_vs_context.png
│   ├── src/
│   │   ├── main.py
│   │   └── prepare_data.py
│   ├── .env
│   ├── README.md
│   └── requirements.txt
│
├── Lab10/
│   ├── data/
│   ├── result/
│   │   ├── dispatcher_tests.json
│   │   ├── examples.md
│   │   ├── individual.json
│   │   ├── metrics.json
│   │   └── results.json
│   ├── src/
│   │   └── main.py
│   ├── .env
│   ├── README.md
│   └── requirements.txt
│
├── Lab11/
│   ├── data/
│   │   ├── assets.json
│   │   ├── incidents.json
│   │   └── ip_reputation.json
│   ├── result/
│   │   ├── metrics.json
│   │   ├── real_results.json
│   │   └── traces_sanitized.json
│   ├── src/
│   ├── .env
│   ├── README.md
│   └── requirements.txt
│
├── Lab12/
│   ├── data/
│   │   ├── synthetic_incidents.json
│   │   └── untrusted_documents.json
│   ├── docs/
│   │   ├── report.md
│   │   └── threat_model.md
│   ├── results/
│   │   ├── .gitkeep
│   │   ├── before_after.json
│   │   ├── comparison.csv
│   │   ├── protocols.json
│   │   ├── real_results.json
│   │   ├── summary.md
│   │   └── tests.csv
│   ├── src/
│   │   ├── adapter_llm.py
│   │   ├── agent12_demo.py
│   │   └── policy.py
│   ├── tests/
│   │   └── test_security.py
│   ├── .env
│   ├── .env.example
│   ├── .gitignore
│   ├── README.md
│   └── requirements.txt
│
├── Lab13/
│   ├── data/
│   │   ├── facts.csv
│   │   ├── queries.csv
│   │   └── responses.csv
│   ├── evidence/
│   │   └── .gitkeep
│   ├── result/
│   ├── results/
│   │   ├── charts/
│   │   │   ├── .gitkeep
│   │   │   ├── 01_by_category.png
│   │   │   ├── 02_brand_vs_nonbrand.png
│   │   │   └── 03_by_system.png
│   │   └── summary.csv
│   ├── scripts/
│   │   ├── adapter_llm.py
│   │   ├── charts.py
│   │   └── geo_audit.py
│   ├── src/
│   │   └── main.py
│   ├── tests/
│   │   └── test_geo_audit.py
│   ├── .env
│   ├── .env.example
│   ├── .gitignore
│   ├── company.md
│   ├── README.md
│   └── requirements.txt
│
└── Reports/
    ├── Отчёт_ЛР1_LLM_API_Дербенев.docx
    ├── Отчёт_ЛР2_Параметры_LLM_Дербенев.docx
    ├── Отчёт_ЛР3_Промпты_Дербенев.docx
    ├── Отчёт_ЛР4_Оценка_качества_Дербенев.docx
    ├── Отчёт_ЛР5_Локальные_LLM_Дербенев.docx
    ├── Отчёт_ЛР6_Локальные_облачные_LLM_Дербенев.docx
    ├── Отчёт_ЛР7_Эмбеддинги_Дербенев.docx
    ├── Отчёт_ЛР8_RAG_Дербенев.docx
    ├── Отчёт_ЛР9_Оптимизация_RAG_Дербенев.docx
    ├── Отчёт_ЛР10_Tool_Calling_Дербенев.docx
    ├── Отчёт_ЛР11_AI_агент_Loop_Дербенев.docx
    ├── Отчёт_ЛР12_Безопасность_LLM_агентов_Дербенев.docx
    ├── Отчёт_ЛР13_GEO_ИИ_поиск_Дербенев.docx
    ├── .gitignore
    └── README.md
```
