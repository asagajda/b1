# Document Q&A Service

Backend-сервис для загрузки PDF-документов, их индексации в векторное хранилище и ответа на вопросы строго по содержимому документа с цитированием фрагментов.

## Архитектура

```
┌──────────────────────────────────────────────────────────────────────┐
│                          FastAPI (app)                               │
│  POST /documents        — загрузка PDF, запуск индексации            │
│  GET  /documents        — список документов                         │
│  GET  /documents/tasks/{id} — статус фоновой задачи                  │
│  POST /questions/{doc_id}/ask — вопрос по документу                  │
└────────┬─────────────────────────────────────────────────────────────┘
         │                         │
         ▼                         ▼
┌─────────────────┐     ┌──────────────────────────────────────────────┐
│  Redis           │     │  Qdrant                                      │
│  • broker Celery │     │  • плотные векторы (dense, cosine)           │
│  • result backend│     │  • разреженные векторы (sparse, BM25)        │
│  • метаданные    │     │  • payload-индекс по doc_id                  │
│    документов    │     │  • гибридный поиск с RRF-слиянием            │
└─────────────────┘     └──────────────────────────────────────────────┘
         │
         ▼
┌──────────────────────────────────────────────────────────────────────┐
│  Celery Worker                                                       │
│  1. pymupdf4llm: PDF → Markdown с маркерами страниц                  │
│  2. LangChain RecursiveCharacterTextSplitter: фрагменты              │
│  3. BM25Encoder: разреженные векторы                                 │
│  4. HuggingFaceEmbeddings (LangChain): плотные эмбеддинги            │
│  5. Upsert в Qdrant                                                  │
│  6. Пересборка глобального BM25 для запросов                         │
└──────────────────────────────────────────────────────────────────────┘

Поиск (при ответе на вопрос):
  Вопрос ──→ Dense Embedding ──┐
          ──→ BM25 Sparse ─────┤──→ Qdrant prefetch + RRF fusion
                               │         │
                               └────→ Reranker (cross-encoder)
                                        │
                                   Top-K фрагментов
                                        │
                                   ChatOllama (Qwen2.5:7b)
                                        │
                                   Ответ + цитаты
```

## Принятые решения

| Решение | Обоснование |
|---------|-------------|
| **Qwen2.5:7b** (Ollama) | Отличное качество русского языка, помещается в 11 ГБ VRAM (Q4_K_M ~5 ГБ) |
| **intfloat/multilingual-e5-base** | Проверенное качество для русского, 768 dim, ~1 ГБ — быстро на CPU |
| **BAAI/bge-reranker-v2-m3** | Мультыязычный реранкер с поддержкой русского, cross-encoder |
| **BM25 собственная реализация** | Полный контроль, прозрачность, совместимость с Qdrant SparseVector |
| **Qdrant RRF fusion в одном запросе** | `prefetch` + fusion — одна сетевая операция вместо двух запросов со склейкой |
| **Redis для метаданных** | Избегаем реляционной БД; метаданные документа + состояние задач в одном месте |
| **Одна коллекция Qdrant** | Фильтрация по `doc_id` вместо создания коллекции на каждый документ |
| **Глобальный BM25 в памяти** | Пересобирается после каждой индексации; нужен для кодирования запросов |

## Технологический стек

- **FastAPI** — HTTP API
- **Celery + Redis** — фоновые задачи
- **Qdrant** — векторное хранилище (гибридный поиск)
- **pymupdf4llm** — парсинг PDF → Markdown
- **LangChain** — чанкинг, эмбеддинги, взаимодействие с LLM
- **sentence-transformers** — загрузка моделей эмбеддингов и реранкера
- **Ollama** — локальный LLM (Qwen2.5:7b)
- **Docker Compose** — оркестрация стека

## Запуск

### Предварительные требования

- Docker и Docker Compose
- NVIDIA GPU с ≥11 ГБ VRAM (1080 Ti и выше)
- NVIDIA Container Toolkit

### 1. Clone и настройка

```bash
cp .env.example .env
# При необходимости отредактируйте .env
```

### 2. Запуск стека

```bash
docker compose up --build -d
```

При первом запуске:
- Скачиваются модели HuggingFace (embedding ~1 ГБ, reranker ~2 ГБ)
- Ollama скачивает модель Qwen2.5:7b (~4.7 ГБ)
- Это может занять 5–15 минут

### 3. Проверка готовности

```bash
# Проверка API
curl http://localhost:8000/health

# Проверка Ollama (модель должна быть загружена)
curl http://localhost:11434/api/tags
```

### 4. Остановка

```bash
docker compose down          # остановить контейнеры
docker compose down -v       # остановить и удалить volumes
```

## API

### Загрузка документа

```bash
curl -X POST http://localhost:8000/documents \
  -F "file=@contract.pdf" \
  -F "title=Договор поставки №42"
```

**Ответ (202):**
```json
{
  "doc_id": "a1b2c3d4-...",
  "title": "Договор поставки №42",
  "task_id": "f47ac10b-...",
  "status": "pending"
}
```

### Статус задачи индексации

```bash
curl http://localhost:8000/documents/tasks/f47ac10b-...
```

**Ответ:**
```json
{
  "task_id": "f47ac10b-...",
  "status": "completed",
  "doc_id": "a1b2c3d4-...",
  "result": {
    "doc_id": "a1b2c3d4-...",
    "num_chunks": 147,
    "status": "completed"
  }
}
```

Возможные статусы: `pending`, `processing`, `completed`, `failed`.

### Список документов

```bash
curl http://localhost:8000/documents
```

**Ответ:**
```json
{
  "documents": [
    {
      "doc_id": "a1b2c3d4-...",
      "title": "Договор поставки №42",
      "status": "completed",
      "num_chunks": 147,
      "created_at": "2025-01-15T10:30:00+00:00",
      "error": null
    }
  ]
}
```

### Вопрос по документу

```bash
curl -X POST http://localhost:8000/questions/a1b2c3d4-.../ask \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Какой штраф за просрочку поставки?",
    "debug": false
  }'
```

**Ответ (ответ найден):**
```json
{
  "answer": "Штраф за просрочку поставки составляет 0,1% от стоимости товара за каждый день просрочки (п. 4.2 договора).",
  "found": true,
  "citations": [
    {
      "text": "За нарушение сроков поставки Поставщик уплачивает Покупателю неустойку в размере 0,1% от стоимости недопоставленного товара за каждый день просрочки.",
      "page": 12,
      "page_to": 12,
      "section": "4.2 Штрафные санкции",
      "chunk_index": 45,
      "score": 8.73
    }
  ]
}
```

**Ответ (ответа нет в документе):**
```json
{
  "answer": "В документе нет сведений, отвечающих на вопрос о порядке возврата товара надлежащего качества.",
  "found": false,
  "citations": []
}
```

### Вопрос с диагностикой

```bash
curl -X POST http://localhost:8000/questions/a1b2c3d4-.../ask \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Какова общая сумма договора?",
    "debug": true
  }'
```

Дополнительно в ответе появляется поле `debug`:
```json
{
  "debug": {
    "dense_candidates": 50,
    "sparse_candidates": 50,
    "fused_candidates": 28,
    "reranked_candidates": 5,
    "used_chunk_indices": [0, 1, 2, 3, 4]
  }
}
```

## Примеры запросов

### Вопрос с точным обозначением (номер пункта, сумма)

```bash
curl -X POST http://localhost:8000/questions/{doc_id}/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Какая сумма указана в пункте 2.1 договора?", "debug": true}'
```

BM25-ветка находит точное совпадение «пункт 2.1», плотная ветка — семантически близкие фрагменты. После RRF-fusion и реранкинга нужный фрагмент оказывается в топе.

### Вопрос, ответа на который нет в документе

```bash
curl -X POST http://localhost:8000/questions/{doc_id}/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Какой курс доллара использовался при расчётах?"}'
```

Сервис вернёт `found: false` и сообщение об отсутствии сведений, даже если модель «знает» ответ из общих знаний.

## Переменные окружения

| Переменная | По умолчанию | Описание |
|-----------|-------------|----------|
| `EMBEDDING_MODEL` | `intfloat/multilingual-e5-base` | Модель плотных эмбеддингов |
| `EMBEDDING_DIM` | `768` | Размерность эмбеддинга |
| `RERANKER_MODEL` | `BAAI/bge-reranker-v2-m3` | Модель реранкера |
| `RERANKER_TOP_K` | `30` | Кандидатов на вход реранкера |
| `RERANKER_OUTPUT_K` | `5` | Фрагментов после реранкинга (→ контекст LLM) |
| `DENSE_SEARCH_LIMIT` | `50` | Кандидатов от dense-ветви |
| `SPARSE_SEARCH_LIMIT` | `50` | Кандидатов от sparse-ветви |
| `FUSION_METHOD` | `rrf` | Метод слияния (Qdrant RRF) |
| `LLM_MODEL` | `qwen2.5:7b` | Модель LLM в Ollama |
| `LLM_TEMPERATURE` | `0.0` | Температура генерации |
| `CHUNK_SIZE` | `1000` | Размер фрагмента (символы) |
| `CHUNK_OVERLAP` | `200` | Перекрытие фрагментов |
| `DEVICE` | `cpu` | Устройство для embedding/reranker |

## Production-доработки

Для использования в production рекомендуется:

1. **Аутентификация и авторизация** — добавить API-ключи или JWT.
2. **Инкрементальный BM25** — вместо полной пересборки глобального индекса после каждой загрузки, использовать добавление/удаление документов.
3. **Горизонтальное масштабирование** — несколько воркеров Celery, шардирование Qdrant.
4. **Кэширование ответов** — Redis-кэш для повторяющихся вопросов.
5. **Мониторинг** — Prometheus-метрики для времени индексации, латентности поиска, ошибок.
6. **Очистка файлов** — удалять PDF после успешной индексации.
7. **Лимиты** — ограничение размера файла, rate limiting.
8. **Persistence BM25** — сохранять глобальный BM25-индекс на диск, чтобы не пересобирать при перезапуске.
9. **GPU для embedding/reranker** — при наличии свободного VRAM, ускорить индексацию и поиск.
10. **Отказоустойчивость** — circuit breaker для LLM, dead-letter queue для упавших задач.

## Структура проекта

```
├── app/
│   ├── main.py              # FastAPI приложение
│   ├── config.py            # Настройки из переменных окружения
│   ├── models/
│   │   └── schemas.py       # Pydantic-модели
│   ├── api/
│   │   ├── documents.py     # Маршруты: загрузка, список, статус задач
│   │   └── questions.py     # Маршрут: вопрос по документу
│   ├── services/
│   │   ├── pdf_parser.py    # PDF → Markdown (pymupdf4llm)
│   │   ├── chunker.py       # Markdown → фрагменты (LangChain)
│   │   ├── bm25_encoder.py  # BM25 sparse encoder
│   │   ├── vector_store.py  # Qdrant: коллекция, upsert, hybrid search
│   │   ├── reranker.py      # Cross-encoder reranker
│   │   ├── llm_service.py   # LLM через LangChain + Ollama
│   │   └── search.py        # Оркестрация поискового пайплайна
│   └── tasks/
│       ├── celery_app.py    # Конфигурация Celery
│       └── indexing.py      # Фоновая задача индексации
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env / .env.example
└── README.md
```
