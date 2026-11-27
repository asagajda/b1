"""Bounded semantic claim verification: input construction and fail-closed policy.

The verifier is a risk-reduction layer, not an infallible guarantee: the same
model family may generate and verify, so errors can correlate. What this
module guarantees mechanically:

- the verifier sees only server-resolved, per-claim cited evidence (never
  unrelated context, never the ability to mint new evidence IDs);
- verdict coverage is exact — one verdict per claim, no unknown or duplicate
  IDs — and anything else fails closed as malformed model output;
- a completed verification with any non-supported verdict (or incomplete
  answer coverage) is a support rejection, distinct from malformed output,
  which the orchestrator may repair at most once.

Pure module: no LLM calls, no I/O.
"""

import logging

from app.api.errors import LLMOutputInvalidError
from app.models.schemas import AnswerDraft, ClaimVerdict, VerificationResult
from app.services.evidence import resolve_cited_chunk

logger = logging.getLogger(__name__)


class ClaimSupportRejected(Exception):
    """Verification completed and one or more claims are not supported.

    Carries claim IDs and verdict values only — never claim or evidence text —
    so repair feedback stays concise and log-safe.
    """

    def __init__(self, unsupported: list[tuple[int, str]], *, covers_all_claims: bool):
        self.unsupported = unsupported
        self.covers_all_claims = covers_all_claims
        super().__init__(
            f"unsupported claims: {[claim_id for claim_id, _ in unsupported]}"
        )

    def feedback(self) -> str:
        """Concise verifier feedback for the single bounded repair call."""
        parts = [f"утверждение {claim_id}: {verdict}" for claim_id, verdict in self.unsupported]
        if not self.covers_all_claims:
            parts.append("ответ не покрывает все необходимые утверждения")
        return "; ".join(parts)


def build_verification_input(
    draft: AnswerDraft, context: list[dict], *, doc_id: str
) -> list[dict]:
    """Resolve each claim's cited evidence server-side.

    Claim IDs are 1-based positions in the draft; evidence texts come only
    from the chunks each claim cites, resolved through the same authorization
    as citation assembly (unknown/foreign/empty evidence rejects the draft
    before any verifier call).
    """
    claims = []
    for position, claim in enumerate(draft.claims, start=1):
        evidence = [
            resolve_cited_chunk(evidence_id, context, doc_id)["text"]
            for evidence_id in claim.evidence_ids
        ]
        claims.append({"claim_id": position, "text": claim.text, "evidence": evidence})
    return claims


def validate_verification(
    result: VerificationResult, *, expected_claim_ids: set[int]
) -> None:
    """Require exactly one verdict per requested claim — fail closed otherwise."""
    seen = [verdict.claim_id for verdict in result.claims]
    if len(seen) != len(set(seen)):
        logger.warning("Verification rejected: duplicate verdict claim IDs")
        raise LLMOutputInvalidError()
    if set(seen) != expected_claim_ids:
        logger.warning(
            "Verification rejected: verdict coverage mismatch (expected %d claims, got %d)",
            len(expected_claim_ids),
            len(seen),
        )
        raise LLMOutputInvalidError()


def ensure_supported(result: VerificationResult) -> None:
    """Every claim supported and the whole answer covered, else reject."""
    unsupported = [
        (verdict.claim_id, verdict.verdict.value)
        for verdict in result.claims
        if verdict.verdict is not ClaimVerdict.SUPPORTED
    ]
    if unsupported or not result.covers_all_claims:
        raise ClaimSupportRejected(unsupported, covers_all_claims=result.covers_all_claims)
