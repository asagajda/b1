# Frozen evaluation

One frozen, source-labeled dataset (`dataset.jsonl`, 20 cases over 4
documents) and three commands that measure the real stack. No paid model, no
parameter grid, no LLM judge: retrieval recall is measured per stage, the QA
contract is verified independently against Qdrant payloads and the canonical
source, and every failure is preserved in one compact JSON report.

## Dataset

- `wb-rer` — the included real document (`wb-rer-35-2016-ru.pdf`, World Bank
  Russia Economic Report No. 35, 88 pages, Russian): exact clause/amount/name,
  paraphrase, multipart, conditional, and absent-fact cases.
- `contract-a` / `contract-b` — generated service agreements with identical
  clause numbers and different values (30 vs 45 days; 0.1%/5% vs 0.05%/10%
  penalty; 5th vs 3rd business day): same-clause/different-value isolation.
  Latin-script because base-14 PDF fonts cannot round-trip Cyrillic in
  generated fixtures; Russian coverage comes from the real document.
- `contract-c` — generated NDA: exact period, conditional termination, absent
  governing law.

Every row records `semantic_review: "pending"` — labels were authored against
the extracted source text and machine-verified to appear on the cited page,
but no human semantic review has happened yet; the report says so instead of
claiming otherwise.

## Commands

The eval stack is disposable and isolated from the dev stack (Redis DBs 2/3,
Qdrant collection `eval_documents`, host port 8001). Dev containers, DBs 0/1,
and the `documents` collection are never touched.

Preparation (once per cache volume; from the repository root). The eval
containers join the dev stack's network, so bring the dev stack up first —
CPU-only with plain `docker compose up -d`, or with Ollama on GPU via
`docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d`:

```bash
docker compose build                       # one shared image
docker volume create b1_eval_uploads
docker run -d --name b1-eval-api --user root --network b1_default -p 127.0.0.1:8001:8000 \
  -e REDIS_URL=redis://b1-redis-1:6379/2 -e CELERY_BROKER_URL=redis://b1-redis-1:6379/2 \
  -e CELERY_RESULT_BACKEND=redis://b1-redis-1:6379/3 \
  -e QDRANT_URL=http://b1-qdrant-1:6333 -e QDRANT_COLLECTION=eval_documents \
  -e LLM_BASE_URL=http://b1-ollama-1:11434 -e UPLOAD_DIR=/app/uploads \
  -e FASTEMBED_CACHE_PATH=/home/app/.cache/fastembed \
  -v b1_eval_uploads:/app/uploads -v b1_hf_cache:/home/app/.cache/huggingface \
  -v b1_fastembed_cache:/home/app/.cache/fastembed b1-app
docker run -d --name b1-eval-worker --user root --network b1_default \
  -e REDIS_URL=redis://b1-redis-1:6379/2 -e CELERY_BROKER_URL=redis://b1-redis-1:6379/2 \
  -e CELERY_RESULT_BACKEND=redis://b1-redis-1:6379/3 \
  -e QDRANT_URL=http://b1-qdrant-1:6333 -e QDRANT_COLLECTION=eval_documents \
  -e LLM_BASE_URL=http://b1-ollama-1:11434 -e UPLOAD_DIR=/app/uploads \
  -e FASTEMBED_CACHE_PATH=/home/app/.cache/fastembed \
  -v b1_eval_uploads:/app/uploads -v b1_hf_cache:/home/app/.cache/huggingface \
  -v b1_fastembed_cache:/home/app/.cache/fastembed \
  b1-app celery -A app.tasks.celery_app worker --loglevel=info --concurrency=1
curl -sf http://localhost:8001/health/ready   # all four components ok
```

(Run `python -m app.prepare_models` first on a cold cache; the Ollama model
is provisioned by Compose as `ollama pull "$LLM_MODEL"`.)

The three commands (identical runner invocation; only the subcommand
changes). Fixtures upload idempotently (content-addressed `Idempotency-Key:
eval-fixture-<id>-<hash>`), so re-runs reuse the published index run while an
intentionally changed fixture uploads as new:

```bash
docker run --rm --user root --network b1_default \
  -e PYTHONPATH=/src -e EVAL_API_URL=http://b1-eval-api:8000 \
  -e EVAL_QDRANT_URL=http://b1-qdrant-1:6333 -e EVAL_QDRANT_COLLECTION=eval_documents \
  -e EVAL_REDIS_URL=redis://b1-redis-1:6379/2 -e EVAL_OUTPUT_DIR=/output \
  -e EVAL_WB_RER_PATH=/fixtures/wb.pdf \
  -e REDIS_URL=redis://b1-redis-1:6379/2 -e QDRANT_URL=http://b1-qdrant-1:6333 \
  -e QDRANT_COLLECTION=eval_documents -e LLM_BASE_URL=http://b1-ollama-1:11434 \
  -e FASTEMBED_CACHE_PATH=/home/app/.cache/fastembed \
  -e GIT_REVISION=$(git rev-parse HEAD) -e GIT_DIRTY=true \
  -v "$PWD:/src" -v "$PWD/eval:/eval:ro" -v /tmp/b1-eval-output:/output \
  -v "$PWD/wb-rer-35-2016-ru.pdf:/fixtures/wb.pdf:ro" -v b1_eval_uploads:/app/uploads \
  -w /src b1-app python -m app.eval.cli retrieval --dataset /eval/dataset.jsonl
```

- `retrieval` — no chat LLM; per-stage gold-evidence recall (dense, sparse,
  fused, reranked, final context). A case fails when answerable gold never
  reaches the final context.
- `qa` — public API answers; found/answerability contract, required and
  forbidden literal facts, and independent citation verification (Qdrant
  payload text, canonical `[char_start:char_end)` slice, page range,
  document identity). API errors are explicit case errors and fail the run.
- `smoke` — six scenarios with captured IDs: upload+ready, exact answer with
  citation page/offset, paraphrase, absent fact, two-document isolation, and
  statelessness (contextless follow-up + 422 on a `history` field).

Exit code is 1 unless every case passed. Scratch reports go to
`EVAL_OUTPUT_DIR` (ignored); `report.json` here is published only after
inspecting an actual run, with every failure preserved.

## Hardware / latency context

Measured on the development machine (GTX 1080 Ti 11 GB, Ollama on GPU,
`qwen2.5:7b`, `LLM_NUM_CTX=8192`, CPU embeddings/reranking). Latencies are
recorded per case in the report (nearest-rank p50/p95); the first QA case
after an Ollama cold start is slower — reported as measured, not warmed up.
These numbers describe this machine only; they are not a model leaderboard.

## Teardown

```bash
docker rm -f b1-eval-api b1-eval-worker
docker volume rm b1_eval_uploads   # only the eval volume; never dev volumes
```
