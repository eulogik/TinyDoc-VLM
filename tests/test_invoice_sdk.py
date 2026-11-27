"""Tests for the multipage invoice SDK path and parity with the evaluation run.

No model calls: a fake engine returns saved/canned page JSON, and the merge
parity test replays the committed page-wise raw rows through both the SDK and
the evaluation merge. If those diverge, the published 10-document result no
longer describes the shipped product path.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SDK = ROOT / "sdk"
EVAL = ROOT / "evaluation" / "invoice"
for path in (SDK, EVAL):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from tinydoc.invoice import (
    InvoicePipeline,
    apply_single_amount_total_fallback,
    check_prediction,
    invoice_schema_is_valid,
    merge_pages,
    page_prompt,
    reconcile_totals,
    retry_tax_is_plausible,
    tax_retry_reason,
)
from tinydoc.pipeline import BaseEngine, _extract_json


class FakeEngine(BaseEngine):
    name = "fake"

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def generate(self, prompt, image_path, num_predict=2048, **kwargs):
        self.calls.append((prompt, image_path, num_predict))
        index = len(self.calls) - 1
        raw = self.responses[index] if index < len(self.responses) else "{}"
        return {"raw": raw, "done_reason": "stop", "eval_count": 1}

    def extract_fields(self, image_path):  # pragma: no cover - not used
        return {}


def _png(path: Path, color=(255, 255, 255)) -> str:
    Image.new("RGB", (60, 80), color).save(path)
    return str(path)


def test_prompt_parity_with_evaluation_module():
    from run_invoice_pagewise import page_prompt as eval_prompt

    for page, total in ((1, 1), (2, 5), (8, 8)):
        assert eval_prompt(page, total) == page_prompt(page, total)
        assert eval_prompt(page, total, 2) == page_prompt(page, total, 2)
        assert eval_prompt(page, total, 3) == page_prompt(page, total, 3)
        assert eval_prompt(page, total, 4) == page_prompt(page, total, 4)


def test_header_prompt_v3_is_header_only_and_states_receipt_rules():
    prompt = page_prompt(1, 1, 3)
    assert "line_items" not in prompt
    assert "prices_include_tax" in prompt
    assert "4.190 = 4.19" in prompt
    assert "EUR for Portuguese documents" in prompt
    assert "customer NIF" in prompt


def test_receipt_rule_prompt_v4_keeps_line_items_and_adds_rules():
    prompt = page_prompt(1, 1, 4)
    assert "line_items" in prompt
    assert "never add tax to a printed total" in prompt
    assert "4.190 = 4.19" in prompt
    assert "customer NIF" in prompt
    assert "sum their VAT amounts" in prompt


def test_sdk_merge_reproduces_the_measured_pagewise_predictions():
    results = ROOT / "evaluation" / "invoice" / "results"
    from run_invoice_pagewise import merge_pages as eval_merge

    checked = 0
    for name in (
        "rows_invoice_qwen3-vl_2b_mp_pagewise.jsonl",
        "rows_invoice_qwen3-vl_2b_mp_pagewise_degraded.jsonl",
    ):
        rows_path = results / name
        if not rows_path.exists():  # pragma: no cover - committed in the repo
            continue
        rows = [
            json.loads(line)
            for line in rows_path.read_text().splitlines()
            if line.strip()
        ]
        assert rows, name
        for row in rows:
            pages = [
                parsed
                for page in row["pages"]
                if (parsed := _extract_json(page.get("raw") or "")) is not None
            ]
            sdk = merge_pages(pages, row["id"])
            evaluation = eval_merge(pages, row["id"])
            assert sdk == evaluation, f"{name}:{row['id']}"
        checked += 1
    if checked == 0:  # pragma: no cover - committed in the repo
        pytest.skip("page-wise rows artifacts not present")


def test_single_page_pipeline_merges_and_validates(tmp_path):
    image = _png(tmp_path / "invoice.png")
    engine = FakeEngine(
        [
            json.dumps(
                {
                    "vendor_name": "Acme Supply",
                    "invoice_number": "INV-001",
                    "invoice_date": "2026-11-01",
                    "due_date": None,
                    "currency": "USD",
                    "document_type": "invoice",
                    "line_items": [
                        {"description": "Paper", "amount": 100.0},
                        {"description": "Tax", "amount": 15.0},
                    ],
                    "subtotal": 100.0,
                    "tax": 15.0,
                    "total": 115.0,
                }
            )
        ]
    )
    result = InvoicePipeline(engine).extract(
        image, with_ocr_totals=False, with_evidence=False
    )
    assert result.page_count == 1
    assert result.fields["vendor_name"] == "Acme Supply"
    assert result.fields["subtotal"] == 100.0
    assert result.fields["total_amount"] == 115.0
    assert result.line_items == [
        {"description": "Paper", "amount": 100.0},
    ]
    assert result.schema_valid is True
    assert result.review_flags == []
    assert result.corrections == []
    assert result.pages[0]["done_reason"] == "stop"
    assert engine.calls[0][2] == 2048
    assert "page 1 of 1" in engine.calls[0][0]


def test_multipage_merge_uses_first_header_and_final_totals(tmp_path):
    page1 = _png(tmp_path / "p1.png")
    page2 = _png(tmp_path / "p2.png")
    engine = FakeEngine(
        [
            json.dumps(
                {
                    "vendor_name": "Acme Supply",
                    "invoice_number": "INV-002",
                    "invoice_date": "2026-11-02",
                    "currency": "ZAR",
                    "document_type": "invoice",
                    "line_items": [
                        {"description": "Paper", "amount": 100.0},
                        {"description": "Carried forward", "amount": 100.0},
                    ],
                    "subtotal": None,
                    "tax": None,
                    "total": None,
                }
            ),
            json.dumps(
                {
                    "vendor_name": "",
                    "invoice_number": "",
                    "invoice_date": None,
                    "currency": "ZAR",
                    "document_type": "invoice",
                    "line_items": [{"description": "Ink", "amount": 50.0}],
                    "subtotal": 150.0,
                    "tax": 22.5,
                    "total": 172.5,
                }
            ),
        ]
    )
    result = InvoicePipeline(engine).extract(
        page1,
        images=[page1, page2],
        with_ocr_totals=False,
        with_evidence=False,
    )
    assert result.page_count == 2
    assert result.fields["vendor_name"] == "Acme Supply"
    assert result.fields["subtotal"] == 150.0
    assert result.fields["total_amount"] == 172.5
    assert [item["description"] for item in result.line_items] == ["Paper", "Ink"]
    assert result.review_flags == []
    assert "page 2 of 2" in engine.calls[1][0]


def test_failed_final_page_is_flagged_and_does_not_reuse_totals(tmp_path):
    page1 = _png(tmp_path / "p1.png")
    page2 = _png(tmp_path / "p2.png")
    engine = FakeEngine(
        [
            json.dumps(
                {
                    "vendor_name": "Acme Supply",
                    "invoice_number": "INV-003",
                    "currency": "USD",
                    "document_type": "invoice",
                    "line_items": [{"description": "Paper", "amount": 100.0}],
                    "subtotal": 100.0,
                    "tax": 15.0,
                    "total": 115.0,
                }
            ),
            "not json",
        ]
    )
    result = InvoicePipeline(engine).extract(
        page1,
        images=[page1, page2],
        with_ocr_totals=False,
        with_evidence=False,
    )
    assert result.page_count == 2
    assert result.fields["line_items"] == [{"description": "Paper", "amount": 100.0}]
    # The final page failed, so its printed totals are unknown. Do not reuse
    # page 1's totals as if they were the document total.
    assert result.fields["total_amount"] is None
    assert "page_2_error" in result.review_flags
    assert "final_page_error" in result.review_flags
    assert "no total" in result.review_flags


def test_ocr_totals_are_applied_with_a_recorded_correction(tmp_path, monkeypatch):
    image = _png(tmp_path / "invoice.png")
    engine = FakeEngine(
        [
            json.dumps(
                {
                    "vendor_name": "Acme",
                    "invoice_number": "INV-003",
                    "currency": "NAD",
                    "document_type": "invoice",
                    "line_items": [{"description": "Paper", "amount": 100.0}],
                    "subtotal": 2508.36,
                    "tax": 762.56,
                    "total": 846.32,
                }
            )
        ]
    )

    monkeypatch.setattr(
        "tinydoc.invoice.read_totals",
        lambda path: {
            "subtotal": 25083.76,
            "tax": 3762.56,
            "total": 28846.32,
            "currency_symbol": "N$",
            "consistent": True,
            "evidence": {
                "subtotal": "Subtotal N$25 083.76",
                "tax": "VAT N$3 762.56",
                "total": "Total N$28 846.32",
            },
        },
    )
    result = InvoicePipeline(engine).extract(
        image, with_ocr_totals=True, with_evidence=True
    )
    assert result.fields["subtotal"] == 25083.76
    assert result.fields["tax"] == 3762.56
    assert result.fields["total_amount"] == 28846.32
    assert result.fields["currency"] == "NAD"
    assert "totals_from_ocr:subtotal+tax+total" in result.corrections
    assert result.ocr_totals["consistent"] is True
    assert result.evidence["total"]["kind"] == "ocr_line"


def test_pdf_pages_are_rendered(tmp_path):
    pytest.importorskip("pypdfium2")
    first = Image.new("RGB", (200, 300), "white")
    second = Image.new("RGB", (200, 300), "grey")
    pdf_path = tmp_path / "two-pages.pdf"
    first.save(pdf_path, save_all=True, append_images=[second])

    engine = FakeEngine(
        [
            json.dumps({"vendor_name": "A", "line_items": [], "total": 10.0}),
            json.dumps({"vendor_name": "A", "line_items": [], "total": 10.0}),
        ]
    )
    result = InvoicePipeline(engine).extract(
        pdf_path, with_ocr_totals=False, with_evidence=False
    )
    assert result.page_count == 2
    assert "page 2 of 2" in engine.calls[1][0]


def test_engine_without_generate_fails_loudly(tmp_path):
    image = _png(tmp_path / "invoice.png")

    class NoGenerate(BaseEngine):
        name = "ocr_regex"

        def extract_fields(self, image_path):
            return {}

    with pytest.raises(RuntimeError, match="cannot run invoice page prompts"):
        InvoicePipeline(NoGenerate()).extract(
            image, with_ocr_totals=False, with_evidence=False
        )


def test_reconcile_and_flags_are_internal_only():
    merged = {
        "subtotal": 100.0,
        "tax": 15.0,
        "total_amount": 116.0,
        "line_items": [{"description": "Paper", "amount": 100.0}],
    }
    repaired, corrections = reconcile_totals(dict(merged))
    assert repaired["tax"] == 16.0
    assert "tax_from_total_subtotal" in corrections

    issues = check_prediction(merged)
    assert [issue["check"] for issue in issues] == ["subtotal_tax_total"]


def test_invoice_schema_rejects_wrong_types():
    good = {
        "vendor_name": "A",
        "invoice_number": "1",
        "invoice_date": "2026-11-01",
        "due_date": None,
        "currency": "USD",
        "subtotal": 1.0,
        "tax": 0.0,
        "total_amount": 1.0,
        "document_type": "invoice",
        "line_items": [{"description": "x", "amount": 1.0}],
    }
    assert invoice_schema_is_valid(good) is True
    bad = dict(good)
    bad["line_items"] = [{"description": "x", "amount": "one"}]
    assert invoice_schema_is_valid(bad) is False


def test_evaluation_ocr_module_is_the_sdk_module():
    import tinydoc.ocr_totals as sdk_ocr
    import totals_ocr

    assert totals_ocr.read_totals is sdk_ocr.read_totals
    assert totals_ocr.parse_totals_lines is sdk_ocr.parse_totals_lines
    assert totals_ocr.apply_totals is sdk_ocr.apply_totals


# --- High-resolution tax retry ---------------------------------------------


def _receipt(tax):
    return {
        "vendor_name": "Acme",
        "invoice_number": "INV-1",
        "invoice_date": "2026-11-01",
        "due_date": None,
        "currency": "EUR",
        "document_type": "receipt",
        "line_items": [],
        "subtotal": 76.85,
        "tax": tax,
        "total": 76.85,
    }


def test_tax_retry_trigger_and_acceptance():
    assert tax_retry_reason({"total_amount": 76.85, "tax": 1609.0}) == (
        "tax_at_least_half_total"
    )
    assert tax_retry_reason({"total_amount": 20.0, "tax": 0.0}) == "tax_nonpositive"
    assert tax_retry_reason({"total_amount": 20.0, "tax": None}) == "tax_missing"
    assert tax_retry_reason({"total_amount": 20.0, "tax": 0.1}) == (
        "tax_under_one_percent"
    )
    assert tax_retry_reason({"total_amount": 100.0, "tax": 15.0}) is None
    assert tax_retry_reason({"total_amount": None, "tax": 1.0}) is None

    assert retry_tax_is_plausible({"total_amount": 76.85}, 14.37) is True
    assert retry_tax_is_plausible({"total_amount": 18.92}, 17.2) is False
    assert retry_tax_is_plausible({"total_amount": 10.0}, 10.0) is False
    assert retry_tax_is_plausible({"total_amount": 10.0}, 0.0) is False
    assert retry_tax_is_plausible({"total_amount": 10.0}, None) is False


def test_pipeline_retries_only_the_implausible_tax(tmp_path):
    image = _png(tmp_path / "receipt.png")
    engine = FakeEngine(
        [
            json.dumps(_receipt(1609.0)),
            json.dumps({"tax": 14.37}),
        ]
    )
    result = InvoicePipeline(engine).extract(
        image,
        max_px=1400,
        retry_tax_px=2400,
        with_ocr_totals=False,
        with_evidence=False,
    )
    assert len(engine.calls) == 2
    assert "page 1 of 1" in engine.calls[1][0]
    assert result.fields["tax"] == 14.37
    assert result.retry["trigger"] == "tax_at_least_half_total"
    assert result.retry["applied"] is True
    assert result.retry["tax_before"] == 1609.0
    assert result.retry["tax_after"] == 14.37
    assert result.retry["tax_candidate"] == 14.37
    assert "tax_from_high_res_retry" in result.corrections
    assert result.method == "page_wise_merge+high_res_tax_retry"
    assert result.to_dict()["retry"]["applied"] is True


def test_tax_retry_keeps_the_first_pass_when_the_candidate_is_implausible(tmp_path):
    image = _png(tmp_path / "receipt.png")
    engine = FakeEngine(
        [
            json.dumps(_receipt(40.0)),
            json.dumps({"tax": 76.85}),
        ]
    )
    result = InvoicePipeline(engine).extract(
        image,
        retry_tax_px=2400,
        with_ocr_totals=False,
        with_evidence=False,
    )
    assert len(engine.calls) == 2
    assert result.fields["tax"] == 40.0
    assert result.retry["applied"] is False
    assert result.retry["tax_candidate"] == 76.85
    assert "tax_from_high_res_retry" not in result.corrections
    assert result.method == "page_wise_merge"


def test_tax_retry_is_off_by_default(tmp_path):
    image = _png(tmp_path / "receipt.png")
    engine = FakeEngine([json.dumps(_receipt(1609.0))])
    result = InvoicePipeline(engine).extract(
        image, with_ocr_totals=False, with_evidence=False
    )
    assert len(engine.calls) == 1
    assert result.fields["tax"] == 1609.0
    assert result.retry is None


def test_tax_retry_does_not_fail_the_extraction(tmp_path):
    image = _png(tmp_path / "receipt.png")

    class FlakyEngine(FakeEngine):
        def generate(self, prompt, image_path, num_predict=2048, **kwargs):
            if self.calls:
                raise TimeoutError("retry timed out")
            return super().generate(prompt, image_path, num_predict)

    engine = FlakyEngine([json.dumps(_receipt(1609.0))])
    result = InvoicePipeline(engine).extract(
        image,
        retry_tax_px=2400,
        with_ocr_totals=False,
        with_evidence=False,
    )
    assert result.fields["tax"] == 1609.0
    assert result.retry["applied"] is False
    assert "TimeoutError" in result.retry["error"]


def test_tax_retry_must_be_higher_resolution(tmp_path):
    image = _png(tmp_path / "receipt.png")
    with pytest.raises(ValueError, match="retry_tax_px must be larger"):
        InvoicePipeline(FakeEngine([])).extract(image, max_px=2400, retry_tax_px=1400)


def test_evaluation_runner_uses_the_sdk_retry_decision(tmp_path):
    import run_invoice_pagewise as eval_runner

    assert eval_runner.tax_retry_reason is tax_retry_reason
    assert eval_runner.retry_tax_is_plausible is retry_tax_is_plausible
    assert (
        eval_runner.apply_single_amount_total_fallback
        is apply_single_amount_total_fallback
    )
    assert eval_runner.find_retry_image(None, "doc") is None
    _png(tmp_path / "doc.png")
    assert eval_runner.find_retry_image(str(tmp_path), "doc") == str(
        tmp_path / "doc.png"
    )


# --- Single-amount total fallback ------------------------------------------


def test_single_amount_total_fallback_reclassifies_tax():
    pred = {"total_amount": None, "subtotal": None, "tax": 1.35}
    info = apply_single_amount_total_fallback(pred)
    assert info == {
        "trigger": "total_from_single_amount_tax",
        "total_before": None,
        "tax_before": 1.35,
        "total_after": 1.35,
        "tax_after": None,
    }
    assert pred == {"total_amount": 1.35, "subtotal": None, "tax": None}


def test_single_amount_total_fallback_does_not_use_a_lone_subtotal():
    # A parking receipt in the targeted probe had 29.40 in subtotal and 4.20
    # printed total; reclassifying subtotal would be wrong.
    pred = {"total_amount": None, "subtotal": 4.37, "tax": None}
    assert apply_single_amount_total_fallback(pred) is None
    assert pred == {"total_amount": None, "subtotal": 4.37, "tax": None}


def test_single_amount_total_fallback_requires_no_line_items():
    pred = {
        "total_amount": None,
        "subtotal": None,
        "tax": 1.35,
        "line_items": [{"description": "Toll", "amount": 1.35}],
    }
    assert apply_single_amount_total_fallback(pred) is None
    assert pred["total_amount"] is None
    assert pred["tax"] == 1.35


def test_single_amount_total_fallback_does_not_guess_when_two_amounts_exist():
    pred = {"total_amount": None, "subtotal": 47.97, "tax": 11.03}
    assert apply_single_amount_total_fallback(pred) is None
    assert pred["total_amount"] is None


def test_single_amount_total_fallback_keeps_a_good_total():
    pred = {"total_amount": 59.0, "subtotal": 59.0, "tax": 11.03}
    assert apply_single_amount_total_fallback(pred) is None
    assert pred["total_amount"] == 59.0

    pred = {"total_amount": 0.0, "subtotal": None, "tax": 4.37, "line_items": []}
    assert apply_single_amount_total_fallback(pred)["total_after"] == 4.37


def test_single_amount_total_fallback_does_nothing_without_an_amount():
    pred = {"total_amount": None, "subtotal": None, "tax": None}
    assert apply_single_amount_total_fallback(pred) is None


def test_pipeline_uses_a_lone_tax_as_the_total(tmp_path):
    image = _png(tmp_path / "toll.png")
    engine = FakeEngine(
        [
            json.dumps(
                {
                    "vendor_name": "Brisa",
                    "invoice_number": "FS 1",
                    "invoice_date": "2019-02-21",
                    "currency": "EUR",
                    "subtotal": None,
                    "tax": 1.35,
                    "total": None,
                }
            )
        ]
    )
    result = InvoicePipeline(engine).extract(
        image,
        with_ocr_totals=False,
        with_evidence=False,
    )
    assert len(engine.calls) == 1
    assert result.fields["total_amount"] == 1.35
    assert result.fields["tax"] is None
    assert result.total_fallback["trigger"] == "total_from_single_amount_tax"
    assert "total_from_single_amount_tax" in result.corrections
    assert "total_from_single_amount_tax" in result.review_flags
    assert result.method == "page_wise_merge+single_amount_total"
    assert result.to_dict()["total_fallback"]["total_after"] == 1.35


def test_pipeline_can_disable_the_total_fallback(tmp_path):
    image = _png(tmp_path / "toll-off.png")
    engine = FakeEngine(
        [
            json.dumps(
                {
                    "vendor_name": "Brisa",
                    "invoice_number": "FS 2",
                    "invoice_date": "2019-02-21",
                    "currency": "EUR",
                    "subtotal": None,
                    "tax": 1.35,
                    "total": None,
                }
            )
        ]
    )
    result = InvoicePipeline(engine).extract(
        image,
        with_ocr_totals=False,
        with_total_fallback=False,
        with_evidence=False,
    )
    assert result.fields["total_amount"] is None
    assert result.fields["tax"] == 1.35
    assert result.total_fallback is None
    assert "total_from_single_amount_tax" not in result.corrections


def test_pipeline_does_not_use_a_lone_subtotal_as_the_total(tmp_path):
    image = _png(tmp_path / "card.png")
    engine = FakeEngine(
        [
            json.dumps(
                {
                    "vendor_name": "CTT",
                    "invoice_number": None,
                    "invoice_date": "2017-10-06",
                    "currency": "EUR",
                    "subtotal": 4.37,
                    "tax": None,
                    "total": None,
                }
            )
        ]
    )
    result = InvoicePipeline(engine).extract(
        image,
        with_ocr_totals=False,
        with_evidence=False,
    )
    assert result.fields["total_amount"] is None
    assert result.total_fallback is None
    assert "total_from_single_amount_subtotal" not in result.corrections
