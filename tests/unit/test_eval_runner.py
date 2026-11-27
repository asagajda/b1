"""Frozen-eval runner unit tests: strict dataset loading, metrics, report.

All collaborators are fakes — no live services, no models, no network. The
contract being pinned: malformed datasets fail with file/line; API errors are
explicit case errors that fail the run; gold context is never substituted for
missing citations; found=false is a valid negative; hashes are deterministic.
"""

import json

import pytest

from app.eval.dataset import DatasetError, load_dataset
from app.eval.runner import (
    build_report,
    confusion_counts,
    ensure_fixtures,
    facts_missing,
    nearest_rank,
    run_qa,
    run_retrieval,
    run_smoke,
    stage_recall,
)


def _row(**overrides):
    row = {
        "case_id": "c1",
        "doc_fixture": "doc-a",
        "question": "What is the term?",
        "expected_found": True,
        "kind": "exact",
        "gold_evidence": {"substring": "30 calendar days", "page": 1},
        "required_facts": ["30"],
    }
    row.update(overrides)
    return row


def _write(tmp_path, rows, name="dataset.jsonl"):
    path = tmp_path / name
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            if isinstance(row, str):
                f.write(row + "\n")
            else:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


# ---------------------------------------------------------------------------
# Dataset loader
# ---------------------------------------------------------------------------


def test_load_valid_dataset_parses_cases(tmp_path):
    path = _write(
        tmp_path,
        [
            _row(),
            _row(
                case_id="c2",
                kind="absent",
                expected_found=False,
                gold_evidence=None,
                required_facts=[],
            ),
        ],
    )
    cases = load_dataset(path)

    assert [c.case_id for c in cases] == ["c1", "c2"]
    assert cases[0].gold_evidence.substring == "30 calendar days"
    assert cases[0].semantic_review == "pending"  # default, honestly unreviewed
    assert cases[1].expected_found is False
    assert cases[1].forbidden_facts == []


def test_blank_lines_are_skipped(tmp_path):
    path = _write(tmp_path, [_row(), "", "   ", _row(case_id="c2")])
    assert len(load_dataset(path)) == 2


def test_malformed_json_fails_with_file_and_line(tmp_path):
    path = _write(tmp_path, [_row(), "{not json"])
    with pytest.raises(DatasetError) as excinfo:
        load_dataset(path)
    message = str(excinfo.value)
    assert str(path) in message
    assert "line 2" in message


def test_schema_violation_fails_with_file_and_line(tmp_path):
    bad = _row()
    del bad["question"]
    path = _write(tmp_path, [_row(case_id="c1"), bad])
    with pytest.raises(DatasetError) as excinfo:
        load_dataset(path)
    assert "line 2" in str(excinfo.value)


def test_duplicate_case_id_rejected_with_line(tmp_path):
    path = _write(tmp_path, [_row(), _row()])
    with pytest.raises(DatasetError, match="line 2"):
        load_dataset(path)


def test_unknown_kind_rejected(tmp_path):
    path = _write(tmp_path, [_row(kind="vibes")])
    with pytest.raises(DatasetError):
        load_dataset(path)


def test_answerable_kinds_require_gold_evidence(tmp_path):
    for kind in ("exact", "paraphrase", "multipart", "conditional", "isolation"):
        path = _write(tmp_path, [_row(kind=kind, gold_evidence=None)])
        with pytest.raises(DatasetError):
            load_dataset(path)


def test_absent_and_stateless_kinds_need_no_gold(tmp_path):
    for kind in ("absent", "stateless"):
        path = _write(
            tmp_path,
            [_row(kind=kind, expected_found=False, gold_evidence=None)],
        )
        assert len(load_dataset(path)) == 1


def test_dataset_sha256_is_deterministic(tmp_path):
    from app.eval.dataset import dataset_sha256

    path = _write(tmp_path, [_row()])
    first = dataset_sha256(path)
    second = dataset_sha256(path)
    assert first == second and len(first) == 64

    other = _write(tmp_path, [_row(case_id="c2")], name="other.jsonl")
    assert dataset_sha256(other) != first


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def test_confusion_counts_answerability():
    pairs = [
        (True, True),   # TP
        (True, False),  # FN
        (False, True),  # FP
        (False, False), # TN
        (True, True),   # TP
    ]
    assert confusion_counts(pairs) == {"tp": 2, "fn": 1, "fp": 1, "tn": 1}


def test_stage_recall_finds_gold_per_stage():
    stages = {
        "dense": ["unrelated text", "nothing here"],
        "sparse": ["the term is 30 calendar days exactly"],
        "fused": ["the term is 30 calendar days exactly"],
        "reranked": ["the term is 30 calendar days exactly"],
        "context": ["other"],
    }
    recall = stage_recall("30 CALENDAR days", stages)
    assert recall == {
        "dense": False,
        "sparse": True,
        "fused": True,
        "reranked": True,
        "context": False,
    }


def test_nearest_rank_percentiles_exact():
    values = [float(v) for v in range(10, 101, 10)]  # 10..100
    assert nearest_rank(values, 50) == 50.0
    assert nearest_rank(values, 95) == 100.0
    assert nearest_rank([5.0], 95) == 5.0
    assert nearest_rank([], 50) is None


def test_facts_missing_is_casefold_and_normalized():
    answer = "The term is 30 Calendar Days, penalty 0.1% per day."
    assert facts_missing(answer, ["30 calendar days", "0.1%"]) == []
    assert facts_missing(answer, ["45 days"]) == ["45 days"]
    # NBSP/normalization tolerance: facts match canonical spacing variants.
    assert facts_missing("ставка 11\u00A0% годовых", ["11 %"]) == []


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _case_result(case_id="c1", status="passed", **overrides):
    result = {
        "case_id": case_id,
        "status": status,
        "checks": {"found_matches": True},
        "failures": [],
        "latency_ms": 12.5,
    }
    result.update(overrides)
    return result


def _build(results, **overrides):
    kwargs = {
        "command": "qa",
        "dataset_path": "eval/dataset.jsonl",
        "dataset_hash": "ab" * 32,
        "results": results,
        "models": {"llm": "qwen2.5:7b"},
        "index_fingerprint": "fp",
        "settings_snapshot": {"fusion_method": "rrf"},
        "revision": "deadbeef",
        "dirty": True,
        "created_at": "2026-11-27T00:00:00+00:00",
    }
    kwargs.update(overrides)
    return build_report(**kwargs)


def test_report_schema_and_determinism():
    first = _build([_case_result()])
    second = _build([_case_result()])
    assert first == second  # identical inputs -> identical report

    assert first["command"] == "qa"
    assert first["code_revision"] == "deadbeef"
    assert first["dirty_tree"] is True
    assert first["dataset_sha256"] == "ab" * 32
    assert first["status"] == "passed"
    assert first["summary"]["total"] == 1
    assert first["summary"]["passed"] == 1
    assert "latency_ms" in first["summary"]
    assert first["semantic_review"] == "pending_manual_checklist"


def test_report_status_failed_on_case_error_and_exit_code():
    report = _build(
        [
            _case_result(),
            _case_result(
                case_id="c2",
                status="error",
                failures=[{"kind": "api_error", "status_code": 503}],
            ),
        ]
    )
    assert report["status"] == "failed"
    assert report["summary"]["errors"] == 1
    assert report["failures"]  # every failure preserved at top level
    from app.eval.cli import exit_code_for

    assert exit_code_for(report) == 1
    assert exit_code_for(_build([_case_result()])) == 0


def test_report_aggregates_confusion_and_recall():
    results = [
        _case_result(
            case_id="a",
            expected_found=True,
            actual_found=True,
            recall={"dense": True, "sparse": False, "fused": True,
                    "reranked": True, "context": True},
        ),
        _case_result(
            case_id="b",
            expected_found=False,
            actual_found=False,
            recall=None,
        ),
    ]
    report = _build(results)
    assert report["answerability"] == {"tp": 1, "fn": 0, "fp": 0, "tn": 1}
    assert report["retrieval_recall"]["dense"] == 1.0
    assert report["retrieval_recall"]["sparse"] == 0.0
    assert report["retrieval_recall"]["context"] == 1.0


# ---------------------------------------------------------------------------
# QA runner (fakes: API, payload lookup, canonical source, clock)
# ---------------------------------------------------------------------------


class FakeApi:
    """Programmable stand-in for the public API client."""

    def __init__(self, responses=None, upload_body=None, status_sequence=None):
        self._responses = responses or {}
        self._upload_body = upload_body or {
            "doc_id": "doc-1",
            "task_id": "task-1",
            "status": "pending",
        }
        self._status_sequence = list(status_sequence or [{"status": "completed"}])
        self.ask_calls = []
        self.upload_calls = []

    def upload(self, *, path, title, idempotency_key):
        self.upload_calls.append(
            {"path": str(path), "title": title, "idempotency_key": idempotency_key}
        )
        return dict(self._upload_body)

    def document_status(self, doc_id):
        if len(self._status_sequence) > 1:
            return self._status_sequence.pop(0)
        return self._status_sequence[0]

    def ask(self, *, doc_id, question, debug=False):
        self.ask_calls.append({"doc_id": doc_id, "question": question, "debug": debug})
        outcome = self._responses.get(question, (200, _answer_body()))
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def ask_raw(self, *, doc_id, payload):
        # The public schema forbids extra fields: history is a 422.
        if "history" in payload:
            return 422, {"error": {"code": "VALIDATION_ERROR"}}
        return self.ask(doc_id=doc_id, question=payload["question"])


def _citation(**overrides):
    # The real Citation wire shape (app.models.schemas.Citation): no doc_id;
    # the start page field is "page".
    citation = {
        "text": "The term is 30 calendar days.",
        "page": 2,
        "page_to": 2,
        "section": "",
        "chunk_index": 3,
        "char_start": 100,
        "char_end": 129,
        "score": 0.99,
    }
    citation.update(overrides)
    return citation


def _answer_body(**overrides):
    body = {
        "answer": "The term is 30 calendar days.",
        "found": True,
        "citations": [_citation()],
        "debug": None,
    }
    body.update(overrides)
    return body


def _payload(**overrides):
    payload = {
        "doc_id": "doc-1",
        "run_id": "run-1",
        "chunk_index": 3,
        "page_from": 2,
        "page_to": 2,
        "text": "The term is 30 calendar days.",
        "char_start": 100,
        "char_end": 129,
    }
    payload.update(overrides)
    return payload


def _canonical():
    text = ["x"] * 200
    text[100:129] = list("The term is 30 calendar days.")
    return "".join(text)


def _qa_case(**overrides):
    from app.eval.dataset import EvalCase

    params = {
        "case_id": "c1",
        "doc_fixture": "doc-a",
        "question": "What is the term?",
        "expected_found": True,
        "kind": "exact",
        "gold_evidence": {"substring": "30 calendar days", "page": 2},
        "required_facts": ["30 calendar days"],
    }
    params.update(overrides)
    return EvalCase(**params)


def _run_qa(cases, api, **kwargs):
    doc_ids = {"doc-a": "doc-1"}
    kwargs.setdefault("payload_for", lambda doc_id, chunk_index: _payload())
    kwargs.setdefault("canonical_text_for", lambda doc_id: _canonical())
    ticks = iter(range(1, 100))
    kwargs.setdefault("clock", lambda: float(next(ticks)))
    return run_qa(cases, doc_ids, api=api, **kwargs)


def test_qa_pass_records_latency_and_captured_ids():
    api = FakeApi()
    (result,) = _run_qa([_qa_case()], api)

    assert result["status"] == "passed"
    assert result["doc_id"] == "doc-1"
    assert result["expected_found"] is True
    assert result["actual_found"] is True
    assert result["latency_ms"] == 1000.0  # fake clock advanced 1s
    assert api.ask_calls[0]["doc_id"] == "doc-1"


def test_qa_api_error_is_explicit_case_error_not_not_found():
    api = FakeApi(responses={"What is the term?": (503, {"error": {"code": "SERVICE_UNAVAILABLE"}})})
    (result,) = _run_qa([_qa_case()], api)

    assert result["status"] == "error"
    assert result["failures"][0]["kind"] == "api_error"
    assert result["failures"][0]["status_code"] == 503
    assert result["actual_found"] is None  # never downgraded to found=false


def test_qa_network_failure_is_case_error():
    api = FakeApi(responses={"What is the term?": ConnectionError("refused")})
    (result,) = _run_qa([_qa_case()], api)
    assert result["status"] == "error"
    assert result["failures"][0]["kind"] == "api_error"


def test_qa_found_mismatch_fails():
    api = FakeApi(responses={"What is the term?": (200, _answer_body(found=False, citations=[], answer="В документе недостаточно сведений для ответа."))})
    (result,) = _run_qa([_qa_case()], api)
    assert result["status"] == "failed"
    kinds = {f["kind"] for f in result["failures"]}
    assert "found_mismatch" in kinds
    # The not-found answer also lacks the required fact — both are reported.
    assert "required_fact_missing" in kinds


def test_qa_found_false_is_a_valid_negative_pass():
    api = FakeApi(
        responses={
            "Missing?": (200, _answer_body(found=False, citations=[], answer="В документе недостаточно сведений для ответа."))
        }
    )
    case = _qa_case(
        case_id="neg", question="Missing?", kind="absent",
        expected_found=False, gold_evidence=None, required_facts=[],
    )
    (result,) = _run_qa([case], api)
    assert result["status"] == "passed"


def test_qa_missing_citations_fail_never_substitute_gold():
    # found=true with zero citations violates the response schema: a protocol
    # error (never a pass, and gold context is never substituted for it).
    api = FakeApi(responses={"What is the term?": (200, _answer_body(citations=[]))})
    (result,) = _run_qa([_qa_case()], api)
    assert result["status"] == "error"
    assert result["actual_found"] is None
    assert [f["kind"] for f in result["failures"]] == ["protocol_error"]


def test_qa_citation_payload_mismatch_fails():
    api = FakeApi()
    (result,) = _run_qa(
        [_qa_case()], api, payload_for=lambda d, c: _payload(text="DIFFERENT")
    )
    assert "citation_payload_mismatch" in {f["kind"] for f in result["failures"]}


def test_qa_citation_offset_mismatch_fails():
    api = FakeApi()
    (result,) = _run_qa(
        [_qa_case()], api, canonical_text_for=lambda d: "no match here" * 30
    )
    assert "citation_offset_mismatch" in {f["kind"] for f in result["failures"]}


def test_qa_cross_document_citation_fails():
    api = FakeApi(
        responses={
            "What is the term?": (
                200,
                _answer_body(citations=[_citation(chunk_index=77)]),
            )
        }
    )
    (result,) = _run_qa(
        [_qa_case()],
        api,
        payload_for=lambda d, c: None,  # not in this document
        sibling_has_text=lambda d, c, text: c == 77,  # but present in a sibling
    )
    assert "cross_document_violation" in {f["kind"] for f in result["failures"]}


def test_qa_unknown_chunk_is_payload_missing_not_cross_document():
    api = FakeApi(
        responses={
            "What is the term?": (
                200,
                _answer_body(citations=[_citation(chunk_index=99)]),
            )
        }
    )
    (result,) = _run_qa(
        [_qa_case()],
        api,
        payload_for=lambda d, c: None,
        sibling_has_text=lambda d, c, text: False,
    )
    kinds = {f["kind"] for f in result["failures"]}
    assert "citation_payload_missing" in kinds
    assert "cross_document_violation" not in kinds


def test_qa_required_and_forbidden_facts():
    api = FakeApi(
        responses={
            "What is the term?": (
                200,
                _answer_body(answer="The term is 45 calendar days at 0.05%."),
            )
        }
    )
    case = _qa_case(forbidden_facts=["0.05%"])
    (result,) = _run_qa([case], api)
    kinds = {f["kind"] for f in result["failures"]}
    assert "required_fact_missing" in kinds  # "30 calendar days" absent
    assert "forbidden_fact_present" in kinds  # sibling-doc value leaked


# ---------------------------------------------------------------------------
# Retrieval runner (no chat LLM anywhere in the path)
# ---------------------------------------------------------------------------


class _FakeEmbedder:
    def embed_query(self, text):
        return [0.1, 0.2]


class _FakeSparse:
    class _Q:
        indices = [1]
        values = [0.5]

    def embed_query(self, text):
        return self._Q()


class _FakeStore:
    def __init__(self, fused):
        self._fused = fused

    def hybrid_search(self, doc_id, run_id, dense_query, sparse_query, limit=None):
        return list(self._fused)


class _FakeRanker:
    def rerank(self, query, candidates, top_k=None):
        return list(candidates)


def test_retrieval_measures_every_stage_without_chat_llm():
    fused = [
        {"text": "the term is 30 calendar days", "chunk_index": 1, "page_from": 2, "page_to": 2},
        {"text": "unrelated", "chunk_index": 2, "page_from": 1, "page_to": 1},
    ]
    branch = {"dense": ["unrelated"], "sparse": ["the term is 30 calendar days"]}
    case = _qa_case()
    results = run_retrieval(
        [case],
        {"doc-a": "doc-1"},
        store=_FakeStore(fused),
        embedder=_FakeEmbedder(),
        sparse=_FakeSparse(),
        ranker=_FakeRanker(),
        branch_texts=lambda doc_id, run_id, d, s: branch,
        run_id_for=lambda doc_id: "run-1",
        clock=iter([1.0, 2.0]).__next__,
    )

    (result,) = results
    assert result["recall"] == {
        "dense": False,
        "sparse": True,
        "fused": True,
        "reranked": True,
        "context": True,
    }
    assert result["status"] == "passed"
    # No chat model is constructed or consulted on the retrieval path: the
    # runner's signature carries no llm collaborator (documented contract).
    import inspect

    assert "llm" not in inspect.signature(run_retrieval).parameters


def test_retrieval_gold_missing_from_context_fails_case():
    case = _qa_case()
    results = run_retrieval(
        [case],
        {"doc-a": "doc-1"},
        store=_FakeStore([{"text": "nothing relevant", "chunk_index": 1, "page_from": 1, "page_to": 1}]),
        embedder=_FakeEmbedder(),
        sparse=_FakeSparse(),
        ranker=_FakeRanker(),
        branch_texts=lambda *a: {"dense": [], "sparse": []},
        run_id_for=lambda doc_id: "run-1",
        clock=iter([1.0, 2.0]).__next__,
    )
    (result,) = results
    assert result["status"] == "failed"
    assert result["failures"][0]["kind"] == "gold_not_in_context"


def test_retrieval_absent_case_skips_recall():
    case = _qa_case(kind="absent", expected_found=False, gold_evidence=None)
    results = run_retrieval(
        [case],
        {"doc-a": "doc-1"},
        store=_FakeStore([]),
        embedder=_FakeEmbedder(),
        sparse=_FakeSparse(),
        ranker=_FakeRanker(),
        branch_texts=lambda *a: {"dense": [], "sparse": []},
        run_id_for=lambda doc_id: "run-1",
        clock=iter([1.0, 2.0]).__next__,
    )
    (result,) = results
    assert result["status"] == "passed"
    assert result["recall"] is None


# ---------------------------------------------------------------------------
# Fixture upload + smoke
# ---------------------------------------------------------------------------


def test_ensure_fixtures_uploads_idempotently_and_polls(tmp_path):
    fixture = tmp_path / "a.pdf"
    fixture.write_bytes(b"%PDF-1.4 fake")
    api = FakeApi(
        status_sequence=[{"status": "processing"}, {"status": "completed", "accepted_run_id": "run-9"}]
    )
    doc_ids = ensure_fixtures(
        api, {"contract-a": fixture}, poll_interval=0, sleep=lambda s: None
    )
    assert doc_ids == {"contract-a": "doc-1"}
    key = api.upload_calls[0]["idempotency_key"]
    assert key.startswith("eval-fixture-contract-a-")  # content-addressed
    assert len(key) == len("eval-fixture-contract-a-") + 12
    assert len(api.upload_calls) == 1  # one upload; polling does not re-upload


def test_ensure_fixtures_failed_document_raises(tmp_path):
    fixture = tmp_path / "a.pdf"
    fixture.write_bytes(b"%PDF-1.4 fake")
    api = FakeApi(status_sequence=[{"status": "failed", "error_message": "boom"}])
    import pytest as _pytest

    with _pytest.raises(Exception, match="contract-a"):
        ensure_fixtures(api, {"contract-a": fixture}, poll_interval=0, sleep=lambda s: None)


def test_smoke_runs_six_scenarios_with_captured_ids(tmp_path):
    fixture = tmp_path / "wb.pdf"
    fixture.write_bytes(b"%PDF-1.4 fake")
    api = FakeApi()
    cases = [
        _qa_case(case_id="ex", kind="exact"),
        _qa_case(case_id="para", kind="paraphrase", question="Paraphrased?"),
        _qa_case(
            case_id="abs", kind="absent", question="Missing?",
            expected_found=False, gold_evidence=None, required_facts=[],
        ),
        _qa_case(case_id="iso-a", kind="isolation", question="Term A?"),
        _qa_case(case_id="iso-b", kind="isolation", question="Term B?", doc_fixture="doc-b"),
        _qa_case(
            case_id="state", kind="stateless", question="And the other?",
            expected_found=False, gold_evidence=None, required_facts=[],
        ),
    ]
    api._responses = {
        "Paraphrased?": (200, _answer_body()),
        "Missing?": (200, _answer_body(found=False, citations=[], answer="В документе недостаточно сведений для ответа.")),
        "Term A?": (200, _answer_body()),
        "Term B?": (200, _answer_body()),
        "And the other?": (200, _answer_body(found=False, citations=[], answer="В документе недостаточно сведений для ответа.")),
    }
    import itertools

    ticks = itertools.count(1.0, 1.0)
    scenarios = run_smoke(
        api,
        {"wb-rer": fixture, "doc-a": fixture, "doc-b": fixture},
        cases,
        clock=lambda: next(ticks),
        sleep=lambda s: None,
    )
    names = [s["scenario"] for s in scenarios]
    assert names == [
        "upload_ready",
        "exact_answer",
        "paraphrase_answer",
        "absent_answer",
        "isolation_pair",
        "statelessness",
    ]
    assert all(s["status"] == "passed" for s in scenarios)
    upload = scenarios[0]
    assert upload["details"]["doc_ids"]["wb-rer"] == "doc-1"  # captured, not placeholder
    statelessness = scenarios[5]
    assert statelessness["details"]["history_rejected_status"] == 422


def test_generated_fixtures_are_byte_deterministic(tmp_path):
    from app.eval.fixtures import _CONTRACTS, _write_pdf

    first = tmp_path / "a1.pdf"
    second = tmp_path / "a2.pdf"
    _write_pdf(first, _CONTRACTS["contract-a"])
    _write_pdf(second, _CONTRACTS["contract-a"])
    assert first.read_bytes() == second.read_bytes()


# ---------------------------------------------------------------------------
# H6: strict protocol, raw evidence, gold coverage, provenance
# ---------------------------------------------------------------------------

from app.models.schemas import NOT_FOUND_ANSWER  # noqa: E402


def _negative_body(**overrides):
    body = {"answer": NOT_FOUND_ANSWER, "found": False, "citations": [], "debug": None}
    body.update(overrides)
    return body


def test_qa_missing_found_field_is_protocol_error_not_refusal():
    api = FakeApi(responses={"What is the term?": (200, {"answer": "x", "citations": []})})
    (result,) = _run_qa([_qa_case(expected_found=False, kind="absent", gold_evidence=None)], api)

    assert result["status"] == "error"
    assert result["actual_found"] is None  # never counted as a correct refusal
    assert [f["kind"] for f in result["failures"]] == ["protocol_error"]


def test_qa_string_false_found_is_protocol_error():
    api = FakeApi(responses={"What is the term?": (200, _answer_body(found="false"))})
    (result,) = _run_qa([_qa_case()], api)

    assert result["status"] == "error"
    assert result["actual_found"] is None
    assert [f["kind"] for f in result["failures"]] == ["protocol_error"]


def test_qa_malformed_citation_is_protocol_error_without_cascading_failures():
    bad = _citation()
    del bad["char_end"]
    api = FakeApi(responses={"What is the term?": (200, _answer_body(citations=[bad]))})
    (result,) = _run_qa([_qa_case(required_facts=["never present fact"])], api)

    assert result["status"] == "error"
    # Only the primary protocol error is recorded — no cascading fact or
    # citation failures derived from an invalid body.
    assert [f["kind"] for f in result["failures"]] == ["protocol_error"]


def test_qa_extra_response_fields_are_protocol_errors():
    api = FakeApi(
        responses={"What is the term?": (200, _answer_body(unexpected_field="x"))}
    )
    (result,) = _run_qa([_qa_case()], api)

    assert result["status"] == "error"
    assert [f["kind"] for f in result["failures"]] == ["protocol_error"]


def test_qa_arbitrary_absence_prose_is_protocol_error():
    api = FakeApi(
        responses={
            "What is the term?": (200, _negative_body(answer="В документе нет таких сведений."))
        }
    )
    (result,) = _run_qa(
        [_qa_case(expected_found=False, kind="absent", gold_evidence=None)], api
    )

    assert result["status"] == "error"
    assert result["actual_found"] is None


def test_qa_valid_negative_response_passes_as_true_negative():
    api = FakeApi(responses={"What is the term?": (200, _negative_body())})
    (result,) = _run_qa(
        [
            _qa_case(
                expected_found=False, kind="absent", gold_evidence=None,
                required_facts=[],
            )
        ],
        api,
    )

    assert result["status"] == "passed"
    assert result["actual_found"] is False
    assert result["answer"] == NOT_FOUND_ANSWER
    assert result["citations"] == []


def test_qa_result_preserves_raw_answer_and_full_citations():
    api = FakeApi()
    (result,) = _run_qa([_qa_case()], api)

    assert result["answer"] == "The term is 30 calendar days."
    assert result["citations"] == [_citation()]
    assert result["citation_count"] == 1


def test_qa_citation_offsets_must_match_the_cited_payload():
    # Citation offsets differ from the payload's own offsets.
    api = FakeApi(
        responses={
            "What is the term?": (200, _answer_body(citations=[_citation(char_start=101)]))
        }
    )
    (result,) = _run_qa([_qa_case()], api)

    kinds = [f["kind"] for f in result["failures"]]
    assert "citation_payload_offset_mismatch" in kinds


def test_qa_repeated_text_offset_must_match_the_cited_payload():
    # The citation text occurs TWICE in the canonical text; the citation's
    # offsets slice the second occurrence while the payload cites the first.
    # A canonical-slice-only check would pass; the payload-offset comparison
    # must fail it.
    text = "The term is 30 calendar days."
    canonical = text + ("x" * 50) + text
    second_start = len(text) + 50
    payload = _payload(char_start=0, char_end=len(text))
    citation = _citation(char_start=second_start, char_end=second_start + len(text))
    api = FakeApi(responses={"What is the term?": (200, _answer_body(citations=[citation]))})
    (result,) = _run_qa(
        [_qa_case()],
        api,
        payload_for=lambda doc_id, chunk_index: payload,
        canonical_text_for=lambda doc_id: canonical,
    )

    kinds = [f["kind"] for f in result["failures"]]
    assert "citation_payload_offset_mismatch" in kinds


# === Gold-evidence citation coverage ===


def test_qa_gold_span_must_be_covered_by_a_returned_citation():
    # Structurally valid citation that does not contain the gold span.
    other = _citation(text="A different clause entirely.", char_start=100, char_end=131)
    payload = _payload(text="A different clause entirely.", char_end=131)
    api = FakeApi(responses={"What is the term?": (200, _answer_body(citations=[other]))})
    (result,) = _run_qa(
        [_qa_case()],
        api,
        payload_for=lambda doc_id, chunk_index: payload,
    )

    kinds = [f["kind"] for f in result["failures"]]
    assert "gold_evidence_not_covered" in kinds


def test_qa_gold_span_on_another_page_is_not_covered():
    payload = _payload(page_from=3, page_to=3)
    citation = _citation(page=3, page_to=3)
    api = FakeApi(responses={"What is the term?": (200, _answer_body(citations=[citation]))})
    (result,) = _run_qa(
        [_qa_case()],  # gold page is 2
        api,
        payload_for=lambda doc_id, chunk_index: payload,
    )

    kinds = [f["kind"] for f in result["failures"]]
    assert "gold_evidence_not_covered" in kinds


def test_qa_multipart_requires_every_gold_span():
    case = _qa_case(
        kind="multipart",
        gold_spans=[
            {"substring": "30 calendar days", "page": 2},
            {"substring": "0.1% penalty", "page": 2},
        ],
    )
    api = FakeApi()  # citation covers only the first span
    (result,) = _run_qa([case], api)

    kinds = [f["kind"] for f in result["failures"]]
    assert "gold_evidence_not_covered" in kinds
    missing = [f for f in result["failures"] if f["kind"] == "gold_evidence_not_covered"]
    assert missing[0]["substring"] == "0.1% penalty"


def test_qa_gold_span_alternative_is_accepted():
    case = _qa_case(
        gold_spans=[
            {
                "substring": "term of thirty days",
                "page": 2,
                "alternatives": [{"substring": "30 calendar days", "page": 2}],
            }
        ]
    )
    api = FakeApi()
    (result,) = _run_qa([case], api)

    assert result["status"] == "passed"


def test_qa_gold_span_cross_page_alternative_is_accepted():
    # The same fact stated elsewhere in the document: a citation of the
    # alternative location covers the span.
    case = _qa_case(
        gold_spans=[
            {
                "substring": "term of thirty days",
                "page": 5,
                "alternatives": [{"substring": "30 calendar days", "page": 2}],
            }
        ]
    )
    api = FakeApi()  # citation is on page 2 with the alternative wording
    (result,) = _run_qa([case], api)

    assert result["status"] == "passed"


def test_report_separates_retrieval_recall_from_citation_coverage():
    results = [
        _case_result(
            case_id="a",
            expected_found=True,
            actual_found=True,
            recall={"dense": True, "context": True},
            gold_coverage={"covered": 1, "total": 2},
        ),
        _case_result(
            case_id="b",
            expected_found=True,
            actual_found=True,
            recall={"dense": True, "context": False},
            gold_coverage={"covered": 2, "total": 2},
        ),
    ]
    report = _build(results)

    assert report["retrieval_recall"]["context"] == 0.5
    assert report["citation_coverage"] == {"covered": 3, "total": 4, "ratio": 0.75}


# === Provenance ===


def test_report_records_fixtures_documents_tree_and_release_label():
    report = _build(
        [_case_result()],
        fixtures={"wb-rer": {"path": "wb.pdf", "sha256": "cd" * 32}},
        documents={"wb-rer": {"doc_id": "doc-1", "index_fingerprint": "fp-1"}},
        source_tree="tree123",
        source_content_sha256="ef" * 32,
        dirty=True,
    )

    assert report["fixtures"]["wb-rer"]["sha256"] == "cd" * 32
    assert report["documents"]["wb-rer"]["index_fingerprint"] == "fp-1"
    assert report["source_tree"] == "tree123"
    assert report["source_content_sha256"] == "ef" * 32
    # A dirty tree is labeled non-release; HEAD alone does not identify code.
    assert report["release"] is False


def test_report_clean_tree_is_release_labeled():
    report = _build([_case_result()], dirty=False)
    assert report["release"] is True


def test_report_carries_per_case_semantic_review_status():
    report = _build([_case_result(semantic_review="pending")])
    assert report["cases"][0]["semantic_review"] == "pending"
    assert report["semantic_review"] == "pending_manual_checklist"


def test_smoke_first_citation_uses_the_public_page_field(tmp_path):
    fixture = tmp_path / "wb.pdf"
    fixture.write_bytes(b"%PDF-1.4 fake")
    api = FakeApi()
    cases = [
        _qa_case(case_id="ex", kind="exact"),
        _qa_case(case_id="para", kind="paraphrase", question="Paraphrased?"),
        _qa_case(
            case_id="abs", kind="absent", question="Missing?",
            expected_found=False, gold_evidence=None, required_facts=[],
        ),
        _qa_case(case_id="iso-a", kind="isolation", question="Term A?"),
        _qa_case(case_id="iso-b", kind="isolation", question="Term B?", doc_fixture="doc-b"),
        _qa_case(
            case_id="state", kind="stateless", question="And the other?",
            expected_found=False, gold_evidence=None, required_facts=[],
        ),
    ]
    api._responses = {
        "Paraphrased?": (200, _answer_body()),
        "Missing?": (200, _answer_body(found=False, citations=[], answer=NOT_FOUND_ANSWER)),
        "Term A?": (200, _answer_body()),
        "Term B?": (200, _answer_body()),
        "And the other?": (200, _answer_body(found=False, citations=[], answer=NOT_FOUND_ANSWER)),
    }
    import itertools

    scenarios = run_smoke(
        api,
        {"wb-rer": fixture, "doc-a": fixture, "doc-b": fixture},
        cases,
        clock=lambda: next(itertools.count(1.0, 1.0)),
        sleep=lambda s: None,
    )

    exact = scenarios[1]
    assert exact["details"]["first_citation"]["page"] == 2
    assert "page_from" not in exact["details"]["first_citation"]
