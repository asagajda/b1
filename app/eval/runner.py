"""Frozen-eval runners and report: retrieval recall, QA contract, smoke.

Metrics and report assembly live here with every collaborator injected, so
the unit suite pins behavior with fakes and the live commands (cli.py) wire
the real stack. The retrieval path uses no chat LLM. The QA path never
substitutes gold context for missing citations and never downgrades an API
error into a silent not-found.
"""

import math
import re

# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def confusion_counts(pairs: list[tuple[bool, bool]]) -> dict:
    """Answerability confusion over (expected_found, actual_found) pairs."""
    counts = {"tp": 0, "fn": 0, "fp": 0, "tn": 0}
    for expected, actual in pairs:
        if expected and actual:
            counts["tp"] += 1
        elif expected and not actual:
            counts["fn"] += 1
        elif not expected and actual:
            counts["fp"] += 1
        else:
            counts["tn"] += 1
    return counts


_WHITESPACE_RUN = re.compile(r"\s+")


def _normalize(text: str) -> str:
    """Casefold + canonical spacing (NBSP/narrow-NBSP collapse) for matching."""
    return _WHITESPACE_RUN.sub(" ", text.replace("\u00a0", " ").replace("\u202f", " ")).casefold().strip()


def stage_recall(gold_substring: str, stages: dict[str, list[str]]) -> dict[str, bool]:
    """Whether the gold evidence substring appears at each retrieval stage."""
    gold = _normalize(gold_substring)
    return {
        stage: any(gold in _normalize(text) for text in texts)
        for stage, texts in stages.items()
    }


def nearest_rank(values: list[float], percentile: float) -> float | None:
    """Nearest-rank percentile: the ceil(p/100 * N)-th smallest value."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(percentile / 100 * len(ordered)))
    return ordered[rank - 1]


def facts_missing(answer: str, facts: list[str]) -> list[str]:
    """Required literals absent from the answer (normalized, casefold)."""
    haystack = _normalize(answer)
    return [fact for fact in facts if _normalize(fact) not in haystack]


def facts_present(answer: str, facts: list[str]) -> list[str]:
    """Forbidden literals that leaked into the answer."""
    haystack = _normalize(answer)
    return [fact for fact in facts if _normalize(fact) in haystack]


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def build_report(
    *,
    command: str,
    dataset_path: str,
    dataset_hash: str,
    results: list[dict],
    models: dict,
    index_fingerprint: str | None = None,
    settings_snapshot: dict,
    revision: str,
    dirty: bool,
    created_at: str,
    fixtures: dict | None = None,
    documents: dict | None = None,
    source_tree: str | None = None,
    source_content_sha256: str | None = None,
) -> dict:
    """One compact report; deterministic for identical inputs.

    Status is "passed" only when every case passed — any assertion failure
    or case error fails the run, and every failure is preserved at the top
    level as well as inside its case. Provenance: per-fixture source hashes
    and per-document accepted index fingerprints (never one arbitrary
    fingerprint for the whole report), the evaluated git tree, and a source
    content hash. A dirty tree is labeled non-release: HEAD alone does not
    identify the evaluated code. Machine status and human semantic-review
    status are reported separately — the latter is never auto-filled.
    """
    passed = [r for r in results if r["status"] == "passed"]
    failed = [r for r in results if r["status"] == "failed"]
    errors = [r for r in results if r["status"] == "error"]

    latencies = [r["latency_ms"] for r in results if r.get("latency_ms") is not None]

    pairs = [
        (r["expected_found"], r["actual_found"])
        for r in results
        if r.get("expected_found") is not None and r.get("actual_found") is not None
    ]

    recall_stages: dict[str, list[bool]] = {}
    for r in results:
        for stage, hit in (r.get("recall") or {}).items():
            recall_stages.setdefault(stage, []).append(bool(hit))
    retrieval_recall = {
        stage: sum(hits) / len(hits) for stage, hits in recall_stages.items()
    }

    covered = sum((r.get("gold_coverage") or {}).get("covered", 0) for r in results)
    total_spans = sum((r.get("gold_coverage") or {}).get("total", 0) for r in results)
    citation_coverage = {
        "covered": covered,
        "total": total_spans,
        "ratio": (covered / total_spans) if total_spans else None,
    }

    failures = [
        {"case_id": r.get("case_id") or r.get("scenario"), **failure}
        for r in results
        for failure in r.get("failures", [])
    ]

    return {
        "command": command,
        "created_at": created_at,
        "code_revision": revision,
        "source_tree": source_tree,
        "source_content_sha256": source_content_sha256,
        "dirty_tree": dirty,
        "release": not dirty,
        "dataset_path": str(dataset_path),
        "dataset_sha256": dataset_hash,
        "models": models,
        "fixtures": fixtures or {},
        "documents": documents or {},
        "index_fingerprint": index_fingerprint,
        "settings": settings_snapshot,
        "status": "passed" if not failed and not errors else "failed",
        "summary": {
            "total": len(results),
            "passed": len(passed),
            "failed": len(failed),
            "errors": len(errors),
            "latency_ms": {
                "p50": nearest_rank(latencies, 50),
                "p95": nearest_rank(latencies, 95),
            },
        },
        "answerability": confusion_counts(pairs),
        "retrieval_recall": retrieval_recall,
        "citation_coverage": citation_coverage,
        "semantic_review": "pending_manual_checklist",
        "cases": results,
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# Fixture upload
# ---------------------------------------------------------------------------


class FixtureError(Exception):
    """A fixture could not be uploaded or indexed; the run cannot continue."""


def ensure_fixtures(
    api,
    fixtures: dict,
    *,
    poll_interval: float = 2.0,
    poll_timeout: float = 900.0,
    sleep=None,
    clock=None,
) -> dict:
    """Upload every fixture idempotently and wait for indexing to complete.

    The Idempotency-Key is derived from the fixture id, so re-runs replay the
    original upload (same doc_id, no reindexing) — eval runs are repeatable.
    """
    import time

    from app.eval.fixtures import FIXTURE_TITLES

    sleep = sleep if sleep is not None else time.sleep
    clock = clock if clock is not None else time.monotonic

    import hashlib
    from pathlib import Path

    doc_ids = {}
    for fixture_id, path in fixtures.items():
        # Content-addressed key: re-runs replay the same upload (same doc_id,
        # no reindexing); an intentionally changed fixture uploads as new
        # instead of conflicting with the frozen key.
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]
        body = api.upload(
            path=path,
            title=FIXTURE_TITLES.get(fixture_id, fixture_id),
            idempotency_key=f"eval-fixture-{fixture_id}-{digest}",
        )
        doc_id = body["doc_id"]
        deadline = clock() + poll_timeout
        while True:
            status = api.document_status(doc_id)
            state = status.get("status")
            if state == "completed":
                break
            if state == "failed":
                raise FixtureError(
                    f"fixture {fixture_id} indexing failed: "
                    f"{status.get('error_message') or 'unknown error'}"
                )
            if clock() > deadline:
                raise FixtureError(
                    f"fixture {fixture_id} not ready within {poll_timeout}s"
                )
            sleep(poll_interval)
        doc_ids[fixture_id] = doc_id
    return doc_ids


# ---------------------------------------------------------------------------
# Case evaluation helpers
# ---------------------------------------------------------------------------


def _case_error(case, doc_id, latency_ms, error_type, **extra):
    return {
        "case_id": case.case_id,
        "doc_id": doc_id,
        "kind": case.kind,
        "status": "error",
        "expected_found": case.expected_found,
        "actual_found": None,  # never downgrade an error to found=false
        "latency_ms": latency_ms,
        "recall": None,
        "failures": [{"kind": "api_error", "error_type": error_type, **extra}],
    }


def _check_citation(
    case, doc_id, citation, payload_for, canonical_text_for, cache, sibling_has_text
):
    """Independent citation verification: Qdrant payload AND canonical slice.

    The Citation wire shape is (text, page, page_to, chunk_index,
    char_start, char_end) — it carries no doc_id, so document ownership is
    proven positively: the citation's text must equal this document's payload
    at that chunk_index, its offsets must equal the payload's OWN offsets
    (a repeated text matching another occurrence is not the cited span), and
    it must slice this document's canonical text. A chunk that exists only
    in a SIBLING document is a cross-document violation.
    """
    failures = []
    chunk_index = citation.get("chunk_index")
    payload = payload_for(doc_id, chunk_index)
    if payload is None:
        if sibling_has_text is not None and sibling_has_text(
            doc_id, chunk_index, citation.get("text", "")
        ):
            failures.append(
                {"kind": "cross_document_violation", "chunk_index": chunk_index}
            )
        else:
            failures.append(
                {"kind": "citation_payload_missing", "chunk_index": chunk_index}
            )
        return failures
    if payload.get("text") != citation.get("text"):
        failures.append({"kind": "citation_payload_mismatch", "chunk_index": chunk_index})
    if (payload.get("char_start"), payload.get("char_end")) != (
        citation.get("char_start"),
        citation.get("char_end"),
    ):
        failures.append(
            {"kind": "citation_payload_offset_mismatch", "chunk_index": chunk_index}
        )
    if doc_id not in cache:
        cache[doc_id] = canonical_text_for(doc_id)
    canonical = cache[doc_id]
    start, end = citation.get("char_start"), citation.get("char_end")
    if (
        not isinstance(start, int)
        or not isinstance(end, int)
        or canonical[start:end] != citation.get("text")
    ):
        failures.append({"kind": "citation_offset_mismatch", "chunk_index": chunk_index})
    citation_page_to = citation.get("page_to") or citation.get("page")
    if (payload.get("page_from"), payload.get("page_to")) != (
        citation.get("page"),
        citation_page_to,
    ):
        failures.append({"kind": "citation_page_mismatch", "chunk_index": chunk_index})
    return failures


def _check_gold_coverage(case, citations) -> tuple[list[dict], dict]:
    """Every labeled gold span must occur in a returned citation on an
    accepted page (the span's own page or an explicitly labeled alternative).

    Returns (failures, coverage) where coverage is {covered, total} for the
    report's citation-coverage metric — kept separate from retrieval recall.
    """
    spans = case.coverage_spans()
    if not case.expected_found or not spans:
        return [], {"covered": 0, "total": 0}
    failures = []
    covered = 0
    for span in spans:
        accepted = {(span.substring, span.page)} | {
            (alt.substring, alt.page) for alt in span.alternatives
        }
        hit = any(
            citation.get("page") == page
            and _normalize(raw) in _normalize(citation.get("text", ""))
            for citation in citations
            for raw, page in accepted
        )
        if hit:
            covered += 1
        else:
            failures.append(
                {
                    "kind": "gold_evidence_not_covered",
                    "substring": span.substring,
                    "page": span.page,
                }
            )
    return failures, {"covered": covered, "total": len(spans)}


def _protocol_error(case, doc_id, latency_ms, detail):
    """The primary protocol error, with no cascading fact/citation failures."""
    return {
        "case_id": case.case_id,
        "doc_id": doc_id,
        "kind": case.kind,
        "status": "error",
        "expected_found": case.expected_found,
        "actual_found": None,  # a malformed body is never a correct refusal
        "latency_ms": latency_ms,
        "recall": None,
        "failures": [{"kind": "protocol_error", "detail": detail}],
    }


def _evaluate_qa_case(case, doc_id, body, latency_ms, payload_for, canonical_text_for, cache, sibling_has_text):
    from pydantic import ValidationError

    from app.models.schemas import AnswerResponse

    try:
        # Strict protocol validation BEFORE any field is read: missing found,
        # string "false", malformed citations, extra fields, and arbitrary
        # absence prose are protocol errors, not answer data.
        response = AnswerResponse.model_validate(body, strict=True)
    except ValidationError as exc:
        first = exc.errors()[0] if exc.errors() else {}
        detail = ".".join(str(part) for part in first.get("loc", ())) or "schema"
        return _protocol_error(case, doc_id, latency_ms, detail)

    failures = []
    actual_found = response.found
    if actual_found != case.expected_found:
        failures.append(
            {
                "kind": "found_mismatch",
                "expected": case.expected_found,
                "actual": actual_found,
            }
        )
    answer = response.answer
    missing = facts_missing(answer, case.required_facts)
    if missing:
        failures.append({"kind": "required_fact_missing", "facts": missing})
    leaked = facts_present(answer, case.forbidden_facts)
    if leaked:
        failures.append({"kind": "forbidden_fact_present", "facts": leaked})

    citations = [citation.model_dump() for citation in response.citations]
    if actual_found and not citations:
        # Gold context is NEVER substituted: a found answer without citations
        # is a failure, full stop.
        failures.append({"kind": "citation_missing"})
    if not actual_found and citations:
        failures.append({"kind": "unexpected_citations"})
    for citation in citations:
        failures.extend(
            _check_citation(
                case, doc_id, citation, payload_for, canonical_text_for, cache,
                sibling_has_text,
            )
        )
    coverage_failures, coverage = _check_gold_coverage(case, citations)
    failures.extend(coverage_failures)

    return {
        "case_id": case.case_id,
        "doc_id": doc_id,
        "kind": case.kind,
        "status": "passed" if not failures else "failed",
        "expected_found": case.expected_found,
        "actual_found": actual_found,
        "latency_ms": latency_ms,
        "recall": None,
        # Raw evidence: the exact answer and full citations, independently
        # traceable; citation_count is a convenience, never a substitute.
        "answer": answer,
        "citations": citations,
        "citation_count": len(citations),
        "gold_coverage": coverage,
        "semantic_review": case.semantic_review,
        "failures": failures,
    }


def run_qa(cases, doc_ids, *, api, payload_for, canonical_text_for, sibling_has_text=None, clock=None):
    """Public-API QA contract run with independent citation verification."""
    import time

    clock = clock if clock is not None else time.monotonic
    results = []
    canonical_cache: dict = {}
    for case in cases:
        doc_id = doc_ids[case.doc_fixture]
        start = clock()
        try:
            status_code, body = api.ask(doc_id=doc_id, question=case.question)
        except Exception as exc:
            results.append(
                _case_error(case, doc_id, (clock() - start) * 1000, type(exc).__name__)
            )
            continue
        latency_ms = (clock() - start) * 1000
        if status_code != 200:
            results.append(
                _case_error(
                    case,
                    doc_id,
                    latency_ms,
                    f"http_{status_code}",
                    status_code=status_code,
                )
            )
            continue
        results.append(
            _evaluate_qa_case(
                case, doc_id, body, latency_ms, payload_for, canonical_text_for,
                canonical_cache, sibling_has_text,
            )
        )
    return results


# ---------------------------------------------------------------------------
# Retrieval runner (measures; no chat LLM anywhere in this path)
# ---------------------------------------------------------------------------


def run_retrieval(
    cases,
    doc_ids,
    *,
    store,
    embedder,
    sparse,
    ranker,
    branch_texts,
    run_id_for,
    clock=None,
):
    """Per-stage gold-evidence recall: dense, sparse, fused, reranked, context.

    A case fails only when answerable gold evidence never reaches the final
    context (gold_not_in_context); other stages are measurements. Absent and
    stateless kinds skip recall (answerability-only cases).
    """
    import time

    from app.services.search import select_context

    clock = clock if clock is not None else time.monotonic
    results = []
    for case in cases:
        doc_id = doc_ids[case.doc_fixture]
        run_id = run_id_for(doc_id)
        start = clock()
        try:
            dense_query = embedder.embed_query(case.question)
            sparse_query = sparse.embed_query(case.question)
            branch = branch_texts(doc_id, run_id, dense_query, sparse_query)
            fused = store.hybrid_search(doc_id, run_id, dense_query, sparse_query)
            reranked = ranker.rerank(case.question, fused)
            selected, _omitted = select_context(reranked, case.question)
        except Exception as exc:
            results.append(
                _case_error(case, doc_id, (clock() - start) * 1000, type(exc).__name__)
            )
            continue
        latency_ms = (clock() - start) * 1000

        recall = None
        if case.gold_evidence is not None:
            stages = {
                "dense": list(branch.get("dense", [])),
                "sparse": list(branch.get("sparse", [])),
                "fused": [c.get("text", "") for c in fused],
                "reranked": [c.get("text", "") for c in reranked],
                "context": [c.get("text", "") for c in selected],
            }
            recall = stage_recall(case.gold_evidence.substring, stages)

        failures = []
        if recall is not None and not recall.get("context", False):
            failures.append({"kind": "gold_not_in_context", "recall": recall})
        results.append(
            {
                "case_id": case.case_id,
                "doc_id": doc_id,
                "kind": case.kind,
                "status": "passed" if not failures else "failed",
                "expected_found": case.expected_found,
                "actual_found": None,
                "latency_ms": latency_ms,
                "recall": recall,
                "failures": failures,
            }
        )
    return results


# ---------------------------------------------------------------------------
# Smoke: six public-API scenarios with captured IDs
# ---------------------------------------------------------------------------

SMOKE_SCENARIOS = (
    "upload_ready",
    "exact_answer",
    "paraphrase_answer",
    "absent_answer",
    "isolation_pair",
    "statelessness",
)


def _first_case(cases, kind, used):
    for case in cases:
        if case.kind == kind and case.case_id not in used:
            used.add(case.case_id)
            return case
    return None


def _smoke_ask(api, doc_id, case):
    """One smoke ask: 200 + found contract + citation presence. Light checks —
    independent payload/offset verification is the QA command's job."""
    status_code, body = api.ask(doc_id=doc_id, question=case.question)
    failures = []
    if status_code != 200:
        failures.append({"kind": "api_error", "status_code": status_code})
        return failures, body
    actual_found = bool(body.get("found"))
    if actual_found != case.expected_found:
        failures.append(
            {"kind": "found_mismatch", "expected": case.expected_found, "actual": actual_found}
        )
    if actual_found and not body.get("citations"):
        failures.append({"kind": "citation_missing"})
    return failures, body


def run_smoke(api, fixtures, cases, *, poll_interval=2.0, sleep=None, clock=None):
    """Six real public-API scenarios; every ID is captured from responses."""
    import time

    clock = clock if clock is not None else time.monotonic
    scenarios = []
    used: set = set()

    def record(name, start, failures, details):
        scenarios.append(
            {
                "scenario": name,
                "status": "passed" if not failures else "failed",
                "latency_ms": (clock() - start) * 1000,
                "details": details,
                "failures": failures,
            }
        )

    # 1. Upload the included PDF and poll to ready (captured doc_id).
    start = clock()
    doc_ids = ensure_fixtures(
        api, fixtures, poll_interval=poll_interval, sleep=sleep, clock=clock
    )
    record("upload_ready", start, [], {"doc_ids": doc_ids})

    # 2-4. Exact / paraphrase / absent on the real document.
    for scenario, kind in (
        ("exact_answer", "exact"),
        ("paraphrase_answer", "paraphrase"),
        ("absent_answer", "absent"),
    ):
        start = clock()
        case = _first_case(cases, kind, used)
        if case is None:
            record(scenario, start, [{"kind": "dataset_gap", "kind_needed": kind}], {})
            continue
        failures, body = _smoke_ask(api, doc_ids[case.doc_fixture], case)
        citations = body.get("citations", []) if isinstance(body, dict) else []
        record(
            scenario,
            start,
            failures,
            {
                "case_id": case.case_id,
                "doc_id": doc_ids[case.doc_fixture],
                "found": body.get("found") if isinstance(body, dict) else None,
                "first_citation": (
                    {
                        # The public citation field is "page" (not page_from).
                        "page": citations[0].get("page"),
                        "char_start": citations[0].get("char_start"),
                        "char_end": citations[0].get("char_end"),
                    }
                    if citations
                    else None
                ),
            },
        )

    # 5. Isolation pair: the same clause in two documents, different values.
    start = clock()
    pair = [
        case
        for case in cases
        if case.kind == "isolation" and case.case_id not in used
    ][:2]
    failures = []
    details = {}
    if len(pair) < 2:
        failures.append({"kind": "dataset_gap", "kind_needed": "isolation x2"})
    else:
        for case in pair:
            used.add(case.case_id)
            ask_failures, body = _smoke_ask(api, doc_ids[case.doc_fixture], case)
            failures.extend(
                {"case_id": case.case_id, **f} for f in ask_failures
            )
            answer = body.get("answer", "") if isinstance(body, dict) else ""
            missing = facts_missing(answer, case.required_facts)
            leaked = facts_present(answer, case.forbidden_facts)
            if missing:
                failures.append(
                    {"case_id": case.case_id, "kind": "required_fact_missing", "facts": missing}
                )
            if leaked:
                failures.append(
                    {"case_id": case.case_id, "kind": "forbidden_fact_present", "facts": leaked}
                )
            details[case.case_id] = {"doc_id": doc_ids[case.doc_fixture], "answer": answer[:200]}
    record("isolation_pair", start, failures, details)

    # 6. Statelessness: a contextless follow-up stays doc-scoped, and a
    # request carrying conversation history is rejected by the schema.
    start = clock()
    failures = []
    details = {}
    stateless = _first_case(cases, "stateless", used)
    probe_doc = doc_ids[stateless.doc_fixture] if stateless else next(iter(doc_ids.values()))
    if stateless is None:
        failures.append({"kind": "dataset_gap", "kind_needed": "stateless"})
    else:
        ask_failures, body = _smoke_ask(api, doc_ids[stateless.doc_fixture], stateless)
        failures.extend(ask_failures)
        details["followup_found"] = body.get("found") if isinstance(body, dict) else None
    status_code, _ = api.ask_raw(
        doc_id=probe_doc,
        payload={"question": "Anything?", "history": [{"role": "user", "content": "x"}]},
    )
    details["history_rejected_status"] = status_code
    if status_code != 422:
        failures.append({"kind": "history_not_rejected", "status_code": status_code})
    record("statelessness", start, failures, details)

    return scenarios
