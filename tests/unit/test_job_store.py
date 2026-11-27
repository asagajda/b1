"""Pure unit tests for the idempotency reservation codec.

The reservation value is the only state a replaying request can trust (the
winner may crash before writing document metadata), so a corrupted or partial
value must be detectable rather than crash the replay path.
"""

from app.services.job_store import parse_reservation, encode_reservation


def test_reservation_roundtrip_preserves_all_fields():
    raw = encode_reservation(
        request_fingerprint="f" * 64,
        doc_id="doc-1",
        task_id="task-1",
        run_id="run-1",
        title="Договор поставки",
    )
    parsed = parse_reservation(raw)
    assert parsed == {
        "request_fingerprint": "f" * 64,
        "doc_id": "doc-1",
        "task_id": "task-1",
        "run_id": "run-1",
        "title": "Договор поставки",
    }


def test_parse_reservation_rejects_garbage():
    assert parse_reservation("not json {") is None
    assert parse_reservation("") is None
    assert parse_reservation('["doc-1"]') is None
    assert parse_reservation('{"doc_id": "x"}') is None  # missing fields


def test_encode_reservation_is_deterministic():
    kwargs = dict(
        request_fingerprint="a" * 64, doc_id="d", task_id="t", run_id="r", title="T"
    )
    assert encode_reservation(**kwargs) == encode_reservation(**kwargs)
