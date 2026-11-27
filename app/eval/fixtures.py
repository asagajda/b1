"""Deterministic eval fixtures: registry and generated contract PDFs.

The generated contracts are Latin-script on purpose: base-14 PDF fonts cannot
round-trip Cyrillic through PyMuPDF-generated files (phase-6 finding), so
Russian-language coverage comes from the included real document. Clause
numbers repeat across contract-a/b with different values — the
same-clause/different-value isolation pair.
"""

from pathlib import Path

FIXTURE_TITLES = {
    "wb-rer": "wb-rer-35-2016-ru.pdf",
    "contract-a": "Eval contract A (30 days, 0.1%/5% penalty, report 5th)",
    "contract-b": "Eval contract B (45 days, 0.05%/10% penalty, report 3rd)",
    "contract-c": "Eval NDA (3-year survival, 60-day termination)",
}

_CONTRACTS = {
    "contract-a": [
        "SERVICE AGREEMENT\n"
        "\n"
        "Clause 1.1: The Contractor shall provide maintenance services for the "
        "Customer fleet.\n"
        "\n"
        "Clause 4.2: The Customer shall pay each invoice within 30 calendar "
        "days of receipt.\n"
        "\n"
        "Clause 7.1: The Contractor shall deliver the monthly report by the "
        "5th business day of each month.",
        "Clause 9.4: Late delivery incurs a penalty of 0.1% of the monthly "
        "fee per day of delay, capped at 5% of the contract price.",
    ],
    "contract-b": [
        "SERVICE AGREEMENT\n"
        "\n"
        "Clause 1.1: The Contractor shall provide maintenance services for the "
        "Customer fleet.\n"
        "\n"
        "Clause 4.2: The Customer shall pay each invoice within 45 calendar "
        "days of receipt.\n"
        "\n"
        "Clause 7.1: The Contractor shall deliver the monthly report by the "
        "3rd business day of each month.",
        "Clause 9.4: Late delivery incurs a penalty of 0.05% of the monthly "
        "fee per day of delay, capped at 10% of the contract price.",
    ],
    "contract-c": [
        "NON-DISCLOSURE AGREEMENT\n"
        "\n"
        "Clause 2.1: The confidentiality obligation survives for 3 years "
        "after termination of this Agreement.\n"
        "\n"
        "Clause 5.3: Either party may terminate this Agreement with 60 days "
        "written notice if the other party breaches a material term.",
    ],
}


class FixtureError(Exception):
    """A required fixture source is missing or cannot be generated."""


def _write_pdf(path: Path, pages: list[str]) -> None:
    import pymupdf

    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        # insert_textbox wraps within the rect; plain insert_text would clip
        # long clause lines at the page edge and lose the gold evidence.
        page.insert_textbox(pymupdf.Rect(72, 72, 540, 770), text, fontsize=11)
    doc.set_metadata({})  # no volatile metadata; content is fully determined
    # no_new_id: without it PyMuPDF writes a random trailer /ID, making the
    # bytes (and therefore the upload fingerprint) differ on every generation.
    doc.save(str(path), deflate=True, no_new_id=True)
    doc.close()


def generate_fixtures(out_dir, *, wb_rer_path) -> dict:
    """Materialize every dataset fixture and return {fixture_id: path}."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    wb = Path(wb_rer_path)
    if not wb.is_file():
        raise FixtureError(f"included PDF fixture not found: {wb}")

    paths = {"wb-rer": wb}
    for fixture_id, pages in _CONTRACTS.items():
        target = out / f"{fixture_id}.pdf"
        _write_pdf(target, pages)
        paths[fixture_id] = target
    return paths
