# Document Q&A Service

Backend-сервис для вопросов по документам: загрузка PDF/DOCX, фоновая
индексация в Qdrant (плотные + разреженные векторы), ответы строго по
содержимому документа с точными цитатами (страница, смещения, исходный текст
фрагмента). Если сведений в документе нет, сервис честно отвечает
`found: false`, а не выдумывает ответ по общим знаниям модели.

## Архитектура

```
┌────────────────────────────────────────────────────────────────────┐
│ FastAPI (app)                                                      │
│  POST /documents                 загрузка PDF/DOCX, запуск         │
│                                  индексации (202 + Idempotency-Key)│
│  GET  /documents                 список документов                 │
│  GET  /documents/{doc_id}        карточка документа                │
│  GET  /documents/{doc_id}/source скачивание нормализованного PDF   │
│  GET  /documents/tasks/{id}      состояние фоновой задачи          │
│  POST /questions/{doc_id}/ask    вопрос по документу (?debug=true) │
│  GET  /health/live | /health/ready  liveness / readiness           │
└──────┬───────────────────────────────────────┬─────────────────────┘
       │                                       │
       ▼                                       ▼
┌─────────────────┐                   ┌──────────────────────────────┐
│ Redis           │                   │ Qdrant                       │
│ • брокер Celery │                   │ • одна коллекция на все      │
│ • result backend│                   │   документы                  │
│ • записи        │                   │ • dense (e5-base, cosine) +  │
│   документов/   │                   │   sparse (Qdrant/bm25 + IDF) │
│   запусков/     │                   │   в одной точке              │
│   идемпотентн.  │                   │ • гибридный запрос с RRF/DBSF│
│   резервирований│                   │   одним вызовом query_points │
│ • AOF everysec: │                   │ • payload-индексы doc_id/run │
│   перезапуск    │                   └──────────────────────────────┘
│   брокера не    │                        ▲
│   откатывает    │                        │
│   состояние     │                        │
└──────┬──────────┘                        │
       │                                   │
       ▼                                   │
┌──────────────────────────────────────────────┴─────────────────────┐
│ Celery Worker (тот же образ, что и app)                            │
│  1. Нормализация: PDF как есть; DOCX → PDF через headless          │
│     LibreOffice; постраничный канонический текст (NFC/LF)          │
│  2. Выборочный OCR (Tesseract rus+eng) только для содержательных   │
│     страниц без текстового слоя; provenance ocr_used               │
│  3. Фрагменты (LangChain text-splitters) с точными смещениями      │
│  4. Эмбеддинги (dense + sparse) → upsert с run_id → сверка         │
│     количества → публикация accepted_run_id                        │
└────────────────────────────────────────────────────────────────────┘
       │
       ▼
┌────────────────────────────────────────────────────────────────────┐
│ Ответ на вопрос (синхронный обработчик, семафор допуска)           │
│  embed → hybrid search (один запрос) → rerank (bge-reranker-v2-m3) │
│  → отбор целых фрагментов в бюджет контекста → одна                │
│  структурированная генерация (ChatOllama; опционально              │
│  openai-совместимый провайдер) → серверная проверка                │
│  доказательств и сборка цитат                                      │
└────────────────────────────────────────────────────────────────────┘
```

Ключевые решения:

- **Запуски индексации (runs).** Каждая попытка индексации пишет точки с
  собственным `run_id` (uuid5 от doc+run+chunk); запросы читают только
  опубликованный `accepted_run_id`. Падение worker'а не оставляет
  «полудокумент»: восстановление при старте допубликовывает завершённые
  запуски и переочередяет прерванные (ограниченное число попыток). Запуск,
  чья брокер-посылка устарела (`RECOVERY_STALE_QUEUE_SECONDS`, по умолчанию
  300 с), считается потерянной и тоже переочередяется — документ не
  остаётся «вечно pending» после потери очереди брокера.
- **Идемпотентность загрузки.** Необязательный заголовок `Idempotency-Key`:
  атомарный `SET NX` в Redis; повтор с тем же ключом и содержимым возвращает
  те же `doc_id/task_id` без переиндексации, конфликт содержимого — 409.
  Загрузка с ключом дополнительно публикует резервирование по хешу
  содержимого, поэтому повторная загрузка тех же байт **без ключа**
  дедуплицируется на уже загруженный документ (дедупликация по хешу не
  действует между разными ключами: два разных ключа — два разных документа).
- **Доказательства вместо доверия.** Модель возвращает только текст
  утверждений и номера фрагментов; сервер проверяет каждый номер, числовые
  значения (включая % и валюты) и собирает цитаты из сохранённых payload —
  модель не может сослаться на несуществующий или чужой фрагмент
  (`EVIDENCE_REJECTED`, 502).
- **Надёжность.** Общий retry/deadline-контур для LLM и Qdrant (классификация
  реальных классов исключений, экспоненциальный backoff с джиттером, учёт
  `Retry-After`, 503 при исчерпании, 504 по дедлайну); семафор допуска на
  `/ask` (429 + `Retry-After`); readiness по метаданным зависимостей без
  генерации; валидация конфигурации при старте (без тихих fallback'ов).

## Покрытие требований задания

| Требование | Реализация |
|---|---|
| Backend API на FastAPI, без UI | `app/main.py`, маршруты `app/api/` |
| Фоновая индексация: Celery + Redis, статус через API | `app/tasks/indexing.py`, `GET /documents/tasks/{id}` |
| Qdrant, одна коллекция, фильтр по doc_id | `app/services/vector_store.py`, payload-индексы `doc_id`, `run_id` |
| Без реляционной БД: payload + Redis | записи в `app/services/job_store.py` |
| Поля payload (doc_id … char_end) | `vector_store.upsert_chunks` (все перечисленные + run_id, ocr_used, fingerprint) |
| Гибридный поиск одним запросом, слияние в Qdrant | `query_points` с двумя `Prefetch` + `FusionQuery` (RRF/DBSF из конфигурации) |
| Обязательный реранкер, лимиты из env | `app/services/reranker.py`, `RERANKER_MODEL/TOP_K/OUTPUT_K` |
| LangChain для фрагментов/эмбеддингов/LLM | text-splitters, HuggingFaceEmbeddings, ChatOllama/ChatOpenAI |
| Валидация ответа Pydantic | `AnswerDraft`/`AnswerResponse`/`Citation` (`app/models/schemas.py`) |
| Ответы только по документу, честный not-found | структурированный draft + серверная авторизация доказательств |
| Без истории диалога | один вызов, два сообщения; поле `history` отклоняется 422 |
| Диагностика по параметру | `debug=true`: ветви/пересечение, кандидаты, context vs cited IDs, тайминги |
| До 100 страниц, индексация минуты | лимит `MAX_DOCUMENT_PAGES=100`, фоновая задача |
| Ошибки и повторные попытки при недоступности | `app/services/reliability.py` (retry/deadline/admission) |
| Настройки в env | `app/config.py`, `.env.example` (все ключи задокументированы) |

## Быстрый старт (CPU)

Требования: Docker с Compose; ~16 ГБ RAM для полного стека на CPU.
NVIDIA Container Toolkit НЕ нужен: базовый compose не запрашивает GPU.

```bash
cp .env.example .env
docker compose build
docker compose up -d          # redis, qdrant, ollama (pull $LLM_MODEL), app, worker
docker compose ps             # дождаться healthy у app
curl -sf http://localhost:8000/health/ready
```

Модели скачиваются при первом старте (HF-кэш в named volume). Для явной
подготовки и офлайн-режима:

```bash
docker compose exec app python -m app.prepare_models          # скачать + показать идентичности
docker compose exec app python -m app.prepare_models --check  # офлайн-гейт: exit 1, если чего-то нет
# далее можно включить HF_HUB_OFFLINE=true / TRANSFORMERS_OFFLINE=true в .env
```

## GPU

GPU используется только для Ollama (генерация) и включается одним
аргументом — override-файлом `docker-compose.gpu.yml` (единственный
reservation на GPU во всём стеке). Эмбеддинги и реранкер остаются на CPU
(`DEVICE=cpu`).

```bash
# Требуется настроенный nvidia-container-toolkit.
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d
```

Про torch в образе: поставляемый образ содержит стандартную PyPI-сборку
torch 2.5.1 с CUDA-рантаймом (пакеты `nvidia-*` в `requirements-lock.txt`) —
это НЕ CPU-only wheel. CUDA-библиотеки просто не используются, пока
`DEVICE=cpu`; `DEVICE=cuda` для эмбеддингов/реранкера технически возможен,
но не является проверенным профилем.

Проверено на GTX 1080 Ti (11 ГБ): `qwen2.5:7b` с `LLM_NUM_CTX=8192` работает
на GPU; эмбеддинги/реранкер на CPU. Проверенный профиль — только этот;
остальные комбинации не прогонялись (см. таблицу моделей).

## Демо (copy-paste, реальные ответы)

Ниже — фактические ответы прогона на включённом документе
`wb-rer-35-2016-ru.pdf` (88 страниц, доклад Всемирного банка). Идентификаторы
захвачены из ответов API, а не выдуманы.

```bash
# 1. Загрузка (поле title передаётся multipart-формой)
curl -s -X POST http://localhost:8000/documents \
  -F "file=@wb-rer-35-2016-ru.pdf" -F "title=Доклад ВБ №35" \
  -H "Idempotency-Key: demo-wb-1"
```

```json
{
  "doc_id": "f250256b-a953-49b4-9d87-8227ac4cadb2",
  "title": "Доклад ВБ №35",
  "task_id": "f6275f26-3667-42bf-a313-a35e6fdb1527",
  "status": "pending",
  "status_url": "/documents/tasks/f6275f26-3667-42bf-a313-a35e6fdb1527",
  "document_url": "/documents/f250256b-a953-49b4-9d87-8227ac4cadb2"
}
```

```bash
# 2. Опрос состояния до "completed" (индексация 88 страниц — десятки секунд)
curl -s http://localhost:8000/documents/tasks/f6275f26-3667-42bf-a313-a35e6fdb1527
```

```json
{
  "task_id": "f6275f26-3667-42bf-a313-a35e6fdb1527",
  "status": "completed",
  "doc_id": "f250256b-a953-49b4-9d87-8227ac4cadb2",
  "result": {"doc_id": "f250256b-a953-49b4-9d87-8227ac4cadb2",
             "run_id": "42a0d96f-48f5-40d7-8d2c-8bf810c0ecd1",
             "num_chunks": 409, "status": "completed"},
  "error": null
}
```

```bash
# 3. Точный вопрос (число) с диагностикой
curl -s -X POST http://localhost:8000/questions/f250256b-a953-49b4-9d87-8227ac4cadb2/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "На сколько процентов сократился реальный ВВП России в 2015 году?", "debug": true}'
```

```json
{
  "answer": "реальный ВВП России сократился на 3,7% в 2015 году.",
  "found": true,
  "citations": [
    {
      "text": "2015  год стал началом сложной адаптации  российской экономики  к воздействию … реальный ВВП России сократился на 3,7% в 2015 году. …",
      "page": 11, "page_to": 11, "section": "",
      "chunk_index": 40, "char_start": 27820, "char_end": 28789,
      "score": 0.9999
    }
  ],
  "debug": {
    "dense_hits": 50, "sparse_hits": 50, "overlap": 31,
    "context_chunk_ids": [40, 44, 24, 53, 46],
    "cited_chunk_ids": [40, 24, 46],
    "omitted_chunk_ids": [],
    "timings_ms": {"embed": 33.1, "search": 12.9, "rerank": 14406.4, "select": 0.03, "llm": 7838.1, "assemble": 0.6, "total": 22291.1},
    "models": {"embedding": "intfloat/multilingual-e5-base", "sparse": "Qdrant/bm25", "reranker": "BAAI/bge-reranker-v2-m3", "llm": "qwen2.5:7b"}
  }
}
```

Обратите внимание на разницу в диагностике: `context_chunk_ids` — что ушло в
контекст модели после реранкера и бюджета; `cited_chunk_ids` — что реально
подтверждено цитатами (подмножество). Полный текст цитаты — точная подстрока
канонического текста документа по смещениям `[char_start, char_end)`.

```bash
# 4. Вопрос, ответа на который в документе нет
curl -s -X POST http://localhost:8000/questions/f250256b-a953-49b4-9d87-8227ac4cadb2/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "Какие меры поддержки органического сельского хозяйства в Краснодарском крае предлагает доклад?"}'
```

```json
{
  "answer": "В документе недостаточно сведений для ответа.",
  "found": false,
  "citations": [],
  "debug": null
}
```

DOCX загружается тем же `POST /documents` (сигнатура проверяется по
содержимому); нормализованный PDF доступен после индексации:
`GET /documents/{doc_id}/source`.

## API и контракт ошибок

Ошибки — единый конверт с серверным request-id (он же в заголовке
`X-Request-ID`):

```json
{"error": {"code": "DOCUMENT_NOT_FOUND", "message": "Document not found", "retryable": false},
 "request_id": "65f98d753632470c966dcc0cd126ca89"}
```

| Код | HTTP | Когда |
|---|---|---|
| `VALIDATION_ERROR` | 422 | схема запроса (включая поле `history` — история не поддерживается) |
| `UNSUPPORTED_MEDIA_TYPE` / `EMPTY_UPLOAD` / `UPLOAD_TOO_LARGE` / `DOCUMENT_TOO_LARGE` | 415/422/413/413 | загрузка |
| `DOCX_CONVERSION_FAILED` / `OCR_REQUIRED` / `DOCUMENT_PAGE_UNREADABLE` / `NO_EXTRACTABLE_TEXT` | 422 | индексация |
| `DOCUMENT_NOT_READY` / `REINDEX_REQUIRED` / `INDEX_CONFIG_CHANGED` / `IDEMPOTENCY_CONFLICT` | 409 | состояние/конфигурация |
| `QUESTION_TOO_LONG` | 422 | вопрос не оставляет места даже минимальному фрагменту |
| `LLM_OUTPUT_INVALID` / `EVIDENCE_REJECTED` / `EMBEDDING_OUTPUT_INVALID` / `RERANKER_OUTPUT_INVALID` | 502 | детерминированные сбои моделей/доказательств (не ретраятся) |
| `SERVICE_UNAVAILABLE` / `DEADLINE_EXCEEDED` / `ADMISSION_REJECTED` | 503/504/429 | временная недоступность (retryable=true, `Retry-After`) |

`/health/live` не зависит от зависимостей; `/health/ready` проверяет
Redis/Qdrant/загруженные модели/метаданные LLM (≤2 с на проверку,
параллельно, 503 с по-компонентным статусом и `Retry-After`).

## Модели

Чат-модель — локальная Ollama (по умолчанию) или любой openai-совместимый
endpoint (`LLM_PROVIDER=openai-compatible`, `LLM_API_KEY`, `LLM_BASE_URL`).
Эмбеддинги и реранкер всегда локальные. Размеры приблизительные (веса без
KV-кэша контекста); «проверено» — только реально прогнанный профиль.

| Модель | Веса | Рекомендуемая память | Статус |
|---|---|---|---|
| `qwen2.5:3b` | ~1,9 ГБ | 16 ГБ RAM для всего CPU-стека | не прогонялась |
| `qwen2.5:7b` (по умолчанию) | ~4,7 ГБ | 8–12 ГБ VRAM или 16+ ГБ RAM | **проверено** (GTX 1080 Ti 11 ГБ, num_ctx 8192) |
| `qwen2.5:14b` | ~9 ГБ | 16+ ГБ VRAM (KV-кэш при 8k контексте существенен) | не прогонялась; на 11 ГБ GPU при 8k контексте может не поместиться |

Смена чат-модели или реранкера **не** требует переиндексации. Смена
эмбеддингов, BM25 или чанкинга меняет индексный отпечаток: ранее загруженные
документы отвечают `409 INDEX_CONFIG_CHANGED` до повторной загрузки.

## Обновление зависимостей

Воспроизводимость зафиксирована на трёх уровнях:

- **Python-зависимости**: образ собирается из полного `requirements-lock.txt`
  (только runtime-пакеты; CI-джоба `runtime-lock` проверяет, что замороженный
  lock соответствует `requirements.txt` в чистом окружении). Обновление:
  изменить `requirements.txt`, пересоздать lock (`pip install -r
  requirements.txt && pip freeze`), прогнать CI.
- **Docker-образы**: базовый `python:3.11-slim` (Dockerfile) и сервисные
  образы compose (`redis`, `qdrant`, `ollama`) запинены по manifest-list
  digest (мультиархитектурному — один digest покрывает все платформы).
  Обновление: `docker buildx imagetools inspect <image>:<tag>`, заменить
  digest осознанно (прочитав changelog), прогнать стек и тесты.
- **Модели**: `EMBEDDING_REVISION` / `RERANKER_REVISION` пинят immutable
  снапшоты HF для runtime-конструкторов и `prepare_models` (пусто = mutable
  тег, не воспроизводимо). LLM провизионируется compose через
  `ollama pull "$LLM_MODEL"`.

## Тесты и оценка

```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m ruff check app tests
python -m mypy app/services/evidence.py app/services/ingestion.py app/services/reliability.py app/services/job_store.py
python -m pytest tests/unit -m "not integration and not live and not ocr" --strict-markers   # быстрый контур, без сервисов
python -m pytest -m integration --strict-markers   # реальные Redis/Qdrant (падают, а не пропускаются)
python -m pytest -m ocr --strict-markers           # реальный Tesseract
python -m pytest -m live --strict-markers          # реальные LibreOffice/OCR/LLM (в образе)
```

Замороженная оценка (20 размеченных случаев на 4 документах: точные факты,
парафразы, многочастные, условные, отсутствующие, изоляция одноимённых
пунктов, бес-контекстный follow-up) — см. `eval/README.md`:

```bash
python -m app.eval.cli retrieval --dataset eval/dataset.jsonl   # recall по стадиям, без chat-LLM
python -m app.eval.cli qa --dataset eval/dataset.jsonl          # контракт ответов + независимая проверка цитат
python -m app.eval.cli smoke --dataset eval/dataset.jsonl       # 6 сценариев с захваченными ID
```

Фактический прогон (`eval/report.json`): retrieval 19/20 (реранкер вытеснил
gold-фрагмент из топ-5 в одном случае), QA 16/20 (два `EVIDENCE_REJECTED` —
модель сослалась на несуществующий номер фрагмента на коротком контексте,
сервер корректно отказал; один пропуск точной цифры в парафразе; один ложный
not-found), smoke 5/6. Все неудачи сохранены в отчёте с разбором.

## Компромиссы и ограничения

- Один синхронный вопрос за раз на процесс (`QA_MAX_CONCURRENT=1`): GPU один,
  параллельная генерация всё равно сериализовалась бы; лишние запросы ждут
  до 30 с, затем 429.
- Реранкер на CPU — самая медленная стадия (~10 с на 30 кандидатов на
  десктопном CPU); ответ целиком ~15–25 с на проверенном профиле.
- OCR — постраничный и только для содержательных страниц без текстового
  слоя; сложные таблицы/колонки в OCR-режиме не распознаются структурно.
- DOCX нормализуется через LibreOffice: вёрстка PDF может отличаться от
  Word (цитаты всегда ссылаются на нормализованный PDF, который можно
  скачать).
- Локальная модель 7B иногда отказывается отвечать при наличии факта или
  ссылается на несуществующий фрагмент на коротком контексте — второе
  превращается в честный 502, а не в выдуманную цитату (см. eval).

## Production-доработки (осознанно НЕ реализовано)

Аутентификация/ACL и мультитенантность; удаление/ретенция документов и
бэкапы; распределённый outbox и реконсиляция брокера; fencing/лиз для
нескольких worker'ов; blue/green-миграции коллекции при смене эмбеддингов;
продвинутый OCR (таблицы, layout); офлайн-дистрибуция весов; независимые
оценочные корпуса; метрики/трейсинг (Prometheus/OpenTelemetry); rate
limiting за пределами одного процесса. Текущие границы: один worker,
одна коллекция, один процесс API.
