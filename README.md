<div align="center">

<img src="docs/assets/og-card.png" alt="TinyDoc — cited document extraction that runs on your machine" width="900">

<p><b>Local-first document extraction with evidence you can check.</b><br>
Schema-valid JSON · exact OCR-span evidence · per-field confidence · Apache 2.0</p>

[![PyPI](https://img.shields.io/pypi/v/tinydoc?color=1E6F5C&label=pypi)](https://pypi.org/project/tinydoc/)
[![Python](https://img.shields.io/pypi/pyversions/tinydoc?color=1E6F5C)](https://pypi.org/project/tinydoc/)
[![CI](https://github.com/eulogik/TinyDoc-VLM/actions/workflows/ci.yml/badge.svg)](https://github.com/eulogik/TinyDoc-VLM/actions)
[![License](https://img.shields.io/badge/license-Apache_2.0-1E6F5C.svg)](LICENSE)
[![HF Space](https://img.shields.io/badge/%F0%9F%A4%97-evidence%20card-1E6F5C)](https://huggingface.co/spaces/eulogik/TinyDoc-VLM)
[![Tests](https://img.shields.io/badge/tests-263-1E6F5C.svg)](tests/)

</div>

## What is TinyDoc?

**TinyDoc is an open-source Python SDK and CLI that turns receipt and invoice
images into schema-validated JSON, with the exact source span and a confidence
score attached to every field.** It runs a local vision-language model through
[Ollama](https://ollama.com) — no API key, no cloud, no telemetry — then adds
schema validation, OCR-span evidence, and field-level review routing.

It is **not** a fine-tuned TinyDoc checkpoint. The reader is a third-party base
model (Qwen2.5-VL-3B or Qwen3-VL-2B-Instruct, Apache 2.0); the product is the
grounded extraction layer around it. The first-party 256M checkpoint is retired
(OCRBench 0.0%) and the SmolVLM2-2.2B SFT track is closed (no gain over base).

**Measured today:** **0.9475** field F1 on SROIE clean-100 with Qwen2.5-VL-3B and
**0.9200** with Qwen3-VL-2B-Instruct at 2× the speed. The ordering reverses on
real phone photos: on the frozen Portuguese holdout the 2B scores **72.0%** vs
**67.9%** for the 3B (**+4.1 points**, document-level McNemar p=0.049). On a
synthetic 181-document invoice probe (one page each), **65.7%** (3B) and
**71.8%** (2B) of documents are fully correct.
A separate **real Portuguese receipt/invoice** probe (five fields) reaches
**72.0%** field accuracy and **22/100** fully correct on a held-out 100-document
set after a merge fix shipped in 0.3.1 (development set: 74.2% / 18). It is not a
supplier-invoice benchmark. Real B2B supplier invoices are still unmeasured. Full provenance and caveats are
in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

<a id="at-a-glance"></a>

| | |
|---|---|
| **Install** | `pip install tinydoc` (0.3.2) · `pip install 'tinydoc[pdf,ui]'` for multipage + local UI |
| **Runtime** | Local Ollama; Python 3.9+; no API key |
| **Readers** | `qwen2.5vl:3b` (SROIE quality) · `qwen3-vl:2b-instruct` (fast; real-photo A/B winner) |
| **Output** | Schema-valid JSON + per-field quote/bbox + confidence + optional overlay PNG |
| **Receipts (SROIE clean-100, scans)** | 0.9475 / 0.9200 field F1 (not external) |
| **Invoices** | 91.9% / 65.7% (3B) · 93.5% / 71.8% (2B) key-header / fully correct, synthetic page 1 |
| **Multipage (all pages)** | 4/10 fully correct vs 0/10 page-1 · 46 pages · 2B · n=10, descriptive |
| **Multipage (page-wise + OCR totals)** | **10/10 fully correct** · 100% key-header (90/90) · 0.848 line F1 · 2B · n=10 · **not a pure VLM score** |
| **Multipage (VLM only, page-wise)** | 6/10 fully correct · 93.3% key-header · 0.848 line F1 · 2B · n=10 |
| **Multipage (degraded, page-wise + OCR)** | 7/8 fully correct · 98.6% key-header · 2/10 documents failed · 2B · n=10 |
| **Real Portuguese probe (5 fields)** | **72.0%** field · **22/100** fully correct on the held-out 100 (2B); paired A/B vs 3B: **72.0% vs 67.9%**, document p=0.049; development 74.2% / 18; 0.3.0 merge 64.8% / 3/100 · shipped in 0.3.1 · 0.3.2 total fallback 404/570, fully 22 |
| **DocVQA (reading)** | 0.829 ANLS / 0.765 exact · 200 public images · single-reference |
| **Not yet measured** | Real B2B supplier invoices, harsher/adversarial scans, real-document line items |
| **License** | Apache 2.0 (SDK); Qwen base models are Apache 2.0 |

## Quick start

```bash
pip install tinydoc==0.3.2

# Pull one local reader (choose one or both)
ollama pull qwen2.5vl:3b            # quality tier
ollama pull qwen3-vl:2b-instruct    # fast tier — use the -instruct tag
```

```python
from tinydoc import ReceiptPipeline

pipe = ReceiptPipeline("ollama:qwen2.5vl:3b")
result = pipe.extract("receipt.jpg")

print(result.fields)        # {"company": ..., "date": ..., "address": ..., "total": ...}
print(result.schema_valid)  # True
print(result.confidence)    # aggregate 0..1, for routing only
for field in result.field_results:
    print(field.name, field.value, field.confidence)
    print("  evidence:", field.evidence.quote, field.evidence.bbox)
```

```bash
tinydoc extract ./receipts/ --engine ollama:qwen2.5vl:3b \
    --out results.jsonl --overlay overlays/
```

### 0.3.2: total recovery on toll and parking receipts

0.3.2 is on PyPI. Some Portuguese toll and parking receipts print a single
amount labelled `Taxa` (fee) and no `Total` line; the reader can put that amount
in `tax` and leave `total` empty. The new deterministic fallback reclassifies a
lone, positive `tax` amount as `total` when the merged page has no subtotal, no
line items, and no total. It makes no model call; if the page has more than one
amount, it does nothing. The fallback is on by default; pass
`--no-total-fallback` to leave a missing total missing.

```bash
pip install tinydoc==0.3.2
tinydoc invoice toll-receipt.jpg --out result.jsonl   # fallback is on by default
```

On the seed-44 development replay it moves field accuracy **401/570 → 404/570**,
total **68 → 71**, and fully-correct documents **19 → 22**, with 3/3 triggers
correct. On a targeted 28-document toll/parking stress set it moves
**111/139 → 114/139** and fully-correct **4 → 7**, again 3/3 triggers correct.
A representative seed-45 fresh sample did not trigger the rule (0/100), so the
evidence is the replay plus the targeted probe, not a population estimate. With
the opt-in tax retry also on, the seed-44 path is **414/570 = 72.6%, fully
24/100**. The published held-out headline remains 72.0% / 22-of-100 on the
seed-43 set. See
[`evaluation/invoice/PT_TOTAL_FALLBACK.md`](evaluation/invoice/PT_TOTAL_FALLBACK.md).

### 0.3.1: merge fix and targeted tax retry

0.3.1 is on PyPI. It ships the preserve-printed-total merge fix behind the
held-out real-document result above, plus an **opt-in** targeted high-resolution
tax retry. The retry re-reads only the final page at 2400 px when the first-pass
printed tax is structurally implausible (missing, non-positive, at least half of
the total, or below 1% of it), and replaces only `tax`, only when the implied VAT
rate is 1.0–27.5%. It is off by default:

```bash
pip install 'tinydoc[pdf,ui]==0.3.2'
tinydoc invoice invoice.pdf --out result.jsonl --retry-tax-px 2400
```

On a fresh 100-document real-photo set that was not used to design the rule, the
retry moves field accuracy **401/570 = 70.4% → 411/570 = 72.1%**, tax
**51/82 → 61/82**, and fully-correct documents **19 → 21**, with zero field
regressions and zero retry errors; 23/100 documents triggered and 12 applied.
See [`evaluation/invoice/PT_TAX_RETRY.md`](evaluation/invoice/PT_TAX_RETRY.md).

### 0.3.0: multipage invoices and the local UI

0.3.0 added the page-wise invoice SDK path and a local Gradio UI:

```bash
pip install 'tinydoc[pdf,ui]'
tinydoc invoice invoice.pdf --out result.jsonl   # page-wise + OCR totals
tinydoc ui                                      # 127.0.0.1:7860, local only
```

```python
from tinydoc import InvoicePipeline

pipe = InvoicePipeline("ollama:qwen3-vl:2b-instruct")
result = pipe.extract("invoice.pdf", with_ocr_totals=True)
print(result.fields)         # key-header fields + line_items
print(result.line_items)     # concatenated in page order
print(result.review_flags)   # arithmetic checks, not model confidence
print(result.corrections)    # every deterministic repair
```

The UI is local-only; it does not upload documents. Invoice fields intentionally
carry no confidence probability. The clean and degraded multipage probes are
10-document synthetic sets; real invoices and harsher scans are still unmeasured.

A run returns a `DocumentResult`; `tinydoc.draw_overlay` renders the cited spans
onto a PNG. The older receipt-only demo is `python demo/app.py --share` (requires Ollama).

> **Large scans:** keep `TINYDOC_OLLAMA_NUM_CTX=8192` (the default). The old
> implicit 4096 rejected 2481×3508 scans with HTTP 400. Never send Ollama
> `format: "json"`; constrained decoding truncates long addresses.

## Architecture

<img src="docs/assets/architecture.svg" alt="TinyDoc architecture: document input, local engine selector with Qwen3-VL 2B or Qwen2.5-VL 3B, schema prompt, trust layer, and cited JSON output" width="100%">

A document enters the **engine selector**, which runs an explicit local VLM with a
schema-driven prompt, and is then passed through the **trust layer**:

- **Schema validation** — reject or repair broken JSON before it reaches your code.
- **OCR-span evidence** — RapidOCR word boxes are aligned to each field, producing
  a quote and bounding box. This is provenance from the page, not a model-predicted box.
- **Field confidence** — a calibrated score for review routing (see caveats below).
- **Review routing** — low-confidence fields can be sent to a human instead of
  silently accepted.

The figure is available as [`SVG`](docs/assets/architecture.svg) and
[`PNG`](docs/assets/architecture.png).

## Measured results

<img src="docs/assets/tiers.svg" alt="Measured TinyDoc results: receipt field F1 94.8% for 3B, 92.0% for 2B, 60.3% first-party hybrid, 37.6% OCR; invoice key-header 91.9% and 93.5%; multipage 10/10 key fields with OCR reconciliation vs 6/10 VLM-only; DocVQA 0.829 single-reference ANLS; latency 7 to 26.5 seconds" width="100%">

Same 100 receipts, same prompt, same scorer, same 8k context, Ollama Q4,
temperature 0:

| System | Field F1 | Address | Schema | Median latency | Errors |
|---|---:|---:|---:|---:|---:|
| **Qwen2.5-VL-3B** — SROIE clean-100 winner | **0.9475** | 0.86 | 1.00 | 14.1 s | 0 |
| **Qwen3-VL-2B-Instruct** — fast; real-photo winner | **0.9200** | 0.84 | 1.00 | **7.0 s** | 0 |
| Hybrid v2 — first-party, opt-in (historical) | 0.603 | 0.37 | 0.93 | ~8 s | — |
| PP-OCR + heuristics | 0.376 | 0.03 | — | — | — |
| Tesseract + regex | 0.227 | — | — | — | — |

On the real Portuguese phone-photo holdout the receipt ordering reverses: 2B
**72.0%** vs 3B **67.9%** (+4.1 points, document-level McNemar p=0.049). The two
probes disagree, so there is no universal reader tier.

**Invoices** — public synthetic benchmark, page 1 only, 181 documents:

| Tier | Key-header accuracy | Fully correct | p50 latency |
|---|---:|---:|---:|
| Qwen2.5-VL-3B | 91.9% | 65.7% | 26.5 s |
| Qwen3-VL-2B-Instruct | **93.5%** | **71.8%** | **16.1 s** |

The 2B is at least as good on this invoice probe and 40% faster; the paired
difference is not significant (p=0.092), so this is *no evidence the 3B is
better on invoices*, not proof that 2B is. It also does not transfer to SROIE
receipts, where the 3B leads; on the real Portuguese photo holdout the 2B leads.
Reader choice is domain-dependent.

**Multipage** — 10 synthetic invoices, 46 pages, 2B. The honest ladder:

| Method | Key-header | Fully correct | Line F1 | p50 |
|---|---:|---:|---:|---:|
| All pages in one request (VLM) | 71.1% (64/90) | 4/10 | 0.322 | 34.7 s |
| One page per request (VLM) | 93.3% (84/90) | 6/10 | 0.848 | 70.7 s |
| + merge reconciliation | 95.6% (86/90) | 8/10 | 0.848 | 70.7 s |
| + OCR printed totals | **100% (90/90)** | **10/10** | 0.848 | 70.7 s |

*All pages in one request:* fully-correct documents rise from **0/10** (page 1
only) to **4/10**; key-header accuracy rises from **63.3%** (57/90) to **71.1%**
(64/90). Two 8-page invoices with 110–117 line items failed with runaway
line-item generation (212–213 fabricated rows), and mean line-item F1 *fell* from
0.418 to 0.322 at the 1400 px render.

*One page per request:* **6/10 fully correct**, **93.3%** key-header, and
**0.848** line F1, with zero parse errors. All 46 pages were read; the two
8-page files now parse with 117/117 and 110/110 line items. Page-wise is ~2×
slower (p50 70.7 s/doc, 16.1 s/page vs 34.7 s/doc, 8.9 s/page).

*Add deterministic reconciliation:* resolving currency from the final printed
page and repairing internally inconsistent amounts reaches **8/10**. Reading
the final-page printed subtotal/tax/total with OCR — accepted only when
`subtotal + tax == total` and the tax rate is plausible — reaches **10/10** on
the benchmark's nine key-header fields. **This is a pipeline result, not a pure
VLM score:** the VLM still reads headers, dates, and line items; OCR reads the
three monetary totals. It uses no gold answers, but it is also not evidence that
the VLM alone can read every total.

The **10/10 has an exact 95% CI of 69.2–100%** (n=10), so treat it as a
descriptive probe. The OCR parser was developed against these same 10 final
pages, so this is **not a held-out test of the OCR layer**. Reconciliation was
measured on the 10-document multipage probe only; the 181-document page-1 table
above remains VLM-only and was not re-run with OCR. Line items remain weak: F1 0.848, all lines right on **1/10**,
and 8/10 trigger a line-sum review flag. OCR adds ~0.2 s/doc; VLM inference
dominates latency. A currency-symbol prompt (v2) was tested and **rejected**: it
scored 81/90 raw and 5/10 fully correct versus 84/90 and 6/10 for v1, so the
canonical run keeps v1 and uses deterministic reconciliation instead. Multipage
is not a straight-through path. The 0.3.2 SDK exposes the page-wise
method, but it is a probe-quality feature, not a production multipage claim.

**Degraded multipage** — the same 10 synthetic invoices and 46 pages, with a
deterministic photo/scan degradation (downscale-then-upscale, rotation, blur,
noise, JPEG 58). **8/10 documents completed**; among those, **7/8 fully
correct**, **71/72 key-header** (98.6%), line F1 **0.795**, and OCR totals were
consistent on **all 10 degraded final pages**. Two documents failed on a page:
one reproducible malformed JSON and one transient Ollama HTTP 500 under memory
pressure. The audit explicitly allows those two failures and lists them. This
is a robustness probe, not a production claim. Artifacts:
`evaluation/invoice/results/summary_invoice_qwen3-vl_2b_mp_pagewise_degraded_ocr.json`,
`compare_invoice_clean_vs_degraded_2b.json`.

### Real Portuguese receipts and invoices (five-field probe)

Every earlier invoice number on this page came from a synthetic, vendor-made
corpus. A separate probe now uses **100 real phone photos** of Portuguese
receipts and simplified invoices (80 from a private company, 20 personal),
CC BY 4.0, with human-transcribed vendor, invoice number, date, currency, tax,
and total. It measures **five fields**, not the nine-field invoice schema, and it
is **not** a B2B supplier-invoice set.

| Set / path | Field accuracy | Documents fully correct |
|---|---:|---:|
| Development, 0.3.0 shipped merge | 374/577 = **64.8%** | 3/100 = **3%** |
| Development, preserve-printed-total merge | 428/577 = **74.2%** | 18/100 = **18%** |
| **Holdout, preserve-printed-total merge (held out)** | 419/582 = **72.0%** | 22/100 = **22%** |

The 0.3.0 merge rewrote a printed total as `subtotal + tax`; on tax-inclusive
receipts that double-counted VAT and turned **50 correct totals into wrong
ones**. Preserving the printed total and tax, and flagging inconsistency instead
of silently repairing it, recovers **53 development documents** without a new
model call. The sealed seed-43 holdout was then run once: field accuracy moved
**−2.2 points** and fully-correct moved **+4.0 points**, so the fix generalizes.

On holdout: currency 96.0%, date 92.9%, total 76.0%, vendor 58.9%, invoice
number 41.8%, tax 64.8%. Tax is the least stable field; the remaining total
errors are the reader's, not the merge's. Three holdout documents were
incomplete: one runaway 2048-token line-item generation, one truncated response
with no completion reason, and one valid JSON with no total. The 0.3.0 wheel on
PyPI does **not** contain the fix; 0.3.1 does. Method, exact intervals, residual
categories, and artifacts:
[`evaluation/invoice/PT_REAL_RESULTS.md`](evaluation/invoice/PT_REAL_RESULTS.md).

0.3.1 also ships a validated targeted tax retry: on a fresh 100-document set
(seed 44) it moves tax 51/82 → 61/82 and field accuracy 401/570 → 411/570
(+10 fields, +1.8 pp), fully correct 19 → 21, with no field regression. It
re-reads only the final page at 2400 px on ~23% of documents, triggered by a
structurally implausible printed tax, and accepts a candidate only when the
implied VAT rate is 1.0–27.5%. See
[`evaluation/invoice/PT_TAX_RETRY.md`](evaluation/invoice/PT_TAX_RETRY.md).

0.3.2 adds the complementary total fallback. On the same seed-44 set, a lone
`Taxa` amount that the reader put in `tax` is reclassified as the total when the
page has no subtotal, no line items, and no total: **401/570 → 404/570**, total
**68 → 71**, fully correct **19 → 22**, 3/3 triggers correct. A targeted
28-document toll/parking stress set moves **111/139 → 114/139** and fully
correct **4 → 7**, also 3/3 correct. The probe also found a subtotal
counterexample (29.40 vs a 4.20 printed total), which is why subtotal is never
reclassified. A representative seed-45 sample triggered the rule 0 times. See
[`evaluation/invoice/PT_TOTAL_FALLBACK.md`](evaluation/invoice/PT_TOTAL_FALLBACK.md).

**DocVQA reading probe** — 200 public images, one question per image, 768 px
mirror, one reference answer. Qwen3-VL-2B-Instruct scores **0.829 ANLS** and
**0.765 exact match**, 0 errors, p50 3.36 s. This measures document reading, not
field extraction. The set is public and may be in pretraining; official DocVQA
uses up to 10 references, so this single-reference number is **not comparable to
leaderboard scores**.

> ⚠️ **These are not external benchmark numbers.** The 100-doc set is a
> duplicate-filtered split of the public SROIE **train** pool; Qwen may have seen
> it during pretraining. The original 100-doc set is **60% leaked** (61/100 also
> appear in public train). Use these numbers for same-document engine comparisons,
> not as a generalization claim. The invoice set is synthetic and vendor-made;
> flagging is 0/7. The separate multipage probe is 10 synthetic documents at
> 1400 px and is descriptive only; two 8-page files failed. Every published
> number must
> recompute from `evaluation/phase0/results/` via
> `python3 evaluation/phase0/recompute_scores.py`.

## What you get back

<img src="docs/assets/trust.svg" alt="TinyDoc result: field name, value, exact evidence quote with page and bbox, and confidence; low confidence routes the field to review" width="100%">

Every non-empty field carries `{quote, page, bbox, confidence}`. Evidence coverage
is **0.798** of non-empty fields on clean-100. Confidence is for **review
routing**, not a probability:

- Evidence-on field ECE is **0.115–0.135** raw and **0.005–0.014** after
  document-grouped isotonic out-of-fold calibration.
- Document-level confidence is **not** calibrated (ECE 0.09–0.10). Do not present
  it as a probability.
- Boxes are OCR spans. VLM-predicted boxes failed the grounding gate
  (hit@0.5 **0.04–0.20** vs **0.70**), so they are not shipped.

## Production notes

TinyDoc is a developer preview, not a straight-through accounts-payable system.
If you deploy it:

- **Route by field.** Send low-confidence fields to a human. Field scores are for
  routing; document scores are not calibrated.
- **Choose the reader per document type.** 3B wins SROIE clean-100 (0.9475 vs
  0.9200 field F1), but 2B wins the real Portuguese phone-photo holdout (72.0%
  vs 67.9%, +4.1 points, document p=0.049). 2B is also faster on invoice
  throughput (93.5% vs 91.9% key-header; not significant). There is no automatic
  router; `auto` uses the 3B plus an OCR floor.
- **Do not trust flags.** Inconsistent and multi-invoice files were flagged 0/7
  times. Run your own arithmetic and duplicate checks.
- **Render every page, and prefer page-wise for long files.** Sending every page
  raised fully-correct documents from 0/10 to 4/10; one page per request raised
  it to 6/10 and 93.3% key-header, fixed the two 8-page runaway failures, and
  more than doubled line-item F1. Adding deterministic reconciliation (last-page
  currency, arithmetic repairs, OCR-read printed totals) reached 10/10 on the
  nine key-header fields, but that is a pipeline result and line items remain
  weak (0.848 F1, 1/10 all right). Page-wise is ~2× slower; OCR adds ~0.2 s/doc.
  The 0.3.2 SDK exposes the page-wise path; that is not a production
  multipage claim.
- **Budget latency.** Receipts 7–14 s/doc; page-1 invoices 16–27 s/doc;
  page-wise multipage 70.7 s/doc p50 (16.1 s/page) on an M4 through Ollama,
  above the 4 s target. Batch work, or wait for an MLX/chunked path.
- **Set context.** 8192 tokens per page for page-wise; 16384 for 5–8 page
  all-pages requests. Never send Ollama `format: "json"`.
- **Measure on your own documents.** Public sets are not your supplier mix; real
  invoices remain unmeasured here.

## FAQ

**What model does TinyDoc use?**
Qwen2.5-VL-3B for quality and Qwen3-VL-2B-Instruct for speed, run locally through
Ollama. Both are Apache 2.0. TinyDoc does not ship its own weights.

**Is TinyDoc a fine-tuned model?**
No. It is an extraction layer: schema prompts, JSON validation and salvage,
OCR-span evidence, confidence, overlays, and a CLI/SDK. The first-party training
tracks were measured, failed to beat the free base model, and were closed.

**Does it work on invoices?**
On a synthetic public benchmark (181 invoices, page 1) it reaches 91.9%/65.7%
(3B) and 93.5%/71.8% (2B) key-header/fully-correct. It is not validated on real
supplier invoices, flagging fails (0/7), and multipage is a 10-document probe.
The 0.3.2 SDK exposes the same page-wise method, but the evidence is
still that probe.

**Does my data leave my machine?**
No. Inference runs against a local Ollama server. There is no hosted API, no
telemetry, and no API key in the SDK.

**Is the confidence calibrated?**
Field-level scores are usable for routing after out-of-fold calibration;
document-level scores are not calibrated. Treat them as triage signals, not
probabilities.

**Does it predict bounding boxes?**
It returns OCR-span boxes, which are page-derived provenance. Model-predicted
boxes were measured and did not meet the 0.70 hit-rate gate, so they are not
claimed or shipped.

**How well does it read documents?**
On a 200-image public DocVQA subset (one question per image, 768 px mirror,
single reference), Qwen3-VL-2B-Instruct scores **0.829 ANLS** and **0.765 exact
match**. The set is public and may be in pretraining, and official DocVQA uses up
to 10 references, so this is a single-reference reading probe, not a leaderboard
number.

**What about multipage PDFs?**
The evaluation harness can send every page, or read one page per request and
merge deterministically. On 10 synthetic multipage invoices (46 pages, 2B),
all-pages gets 4/10 fully correct and 71.1% key-header, with two 8-page runaway
failures. Page-wise VLM gets **6/10 fully correct**, **93.3% key-header**, and
**0.848 line F1**, with zero parse errors. Adding deterministic reconciliation —
last-page currency, arithmetic repairs, and OCR-read printed totals accepted only
when `subtotal + tax == total` — reaches **10/10** on the nine key-header fields.
That is a **pipeline result, not a pure VLM score**, the exact 95% CI is
69.2–100% at n=10, line items are all right on only 1/10, and OCR adds ~0.2 s/doc.
The 0.3.2 SDK exposes the page-wise path, but it is not a
straight-through production claim. A deterministic degraded copy of the same
pages completed 8/10 documents with 7/8 fully correct and 71/72 key-header; two
pages failed (one malformed JSON, one transient Ollama HTTP 500).

**How does it compare with OCR + regex?**
On the same 100 receipts, the 3B + trust layer scores 0.9475 field F1 versus
0.376 for PP-OCR + heuristics and 0.227 for Tesseract + regex. The gain comes from
reading the page, not from a bigger rulebook.

**Why not release a TinyDoc model?**
Because the measured first-party checkpoints were worse than the free base model.
Releasing a relabeled Qwen checkpoint would misrepresent the work. The plan for a
conditional first-party adapter is in [`docs/v3_plan.md`](docs/v3_plan.md).

**What is the license?**
Apache 2.0 for the SDK. The Qwen base models are Apache 2.0; check the model card
for their terms.

## Engines

| Engine id | What it does |
|---|---|
| `ollama` / `ollama:qwen2.5vl:3b` | SROIE clean-100 winner; free, local |
| `ollama:qwen3-vl:2b-instruct` | Fast reader; real-photo A/B winner; use the `-instruct` tag, not the thinking tag |
| `auto` | Ollama 3B if reachable; OCR floor if the schema would fail; no domain router |
| `ocr_regex` | Offline floor (Tesseract + rules) |
| `mlx_2p2b` | Legacy v2 edge engine (MLX SmolVLM2-2.2B 4-bit) |
| `hybrid_2p2b` | Legacy v2 product path: MLX fields + frozen F3 OCR address |

## Model status

| Artifact | Status | Evidence |
|---|---|---|
| **TinyDoc 3.0 engine** (Qwen2.5-VL-3B / Qwen3-VL-2B + trust layer) | ✅ **Current** | 0.9475 / 0.9200 clean-100; zero errors; schema 1.00 |
| Hybrid v2 (`hybrid_2p2b`, MLX + Tesseract F3) | 🚢 Shipped 2026-10-07, superseded | 0.603 clean-100; address 0.37; paired address 31/7/62 |
| SmolVLM2-2.2B SFT / vision LoRA | ❌ Closed | Base 0.536; clean-100 LoRA 0.535–0.540; vision LoRA 0.0395 / 0.4277 |
| TinyDoc-VLM-256M | ⚠️ Retired research checkpoint | OCRBench **0.0%** (n=999 scored); no performance claims |
| Multipage invoice path (eval harness) | 🧪 Probe | All-pages 4/10; page-wise VLM 6/10; + OCR totals **10/10** key-header (90/90) but 0.848 line F1 and ~2× slower; degraded copy 7/8 fully correct with 2 page failures; 0.3.2 SDK exposes the page-wise path, probe-quality only |
| TinyDoc-2B grounded LoRA (v3.1) | 🧪 Conditional | Only if v3.0 leaves a measured invoice/grounding residual |

The honest one-liner: **the evaluation harness and product layer are real; the
old first-party models are not competitive.** The current product is a strong
third-party reader behind a grounded extraction layer.

## Evaluation and honesty

- **SROIE clean-100** is a duplicate-filtered split of the public SROIE train
  pool (`source: sroie_public_train_clean`), not an external test set.
- The original 100-doc SROIE set is **60% leaked** (61/100 also appear in the
  public train split; perceptual match across two resamplers). Its 0.870 headline
  is retained only as a historical, caveated number.
- **FUNSD** is a transfer probe with nonstandard gold mapping; never cite it as a
  leaderboard number.
- **Multipage** is a 10-document synthetic probe at 1400 px, 2B only. All-pages
  gets 4/10 fully correct with two 8-page runaway failures; page-wise VLM gets
  6/10 and 93.3% key-header; deterministic reconciliation plus OCR totals reaches
  10/10 key-header. The last is a **pipeline** result, not a pure VLM score: OCR
  reads the printed monetary totals. The exact 95% CI at 10/10 is 69.2–100%
  (n=10), line items are all right on 1/10, and line-item F1 is not comparable
  to the 1800 px page-1 run. Do not call it a production multipage claim.
- **DocVQA** is a 200-image public reading probe with a single reference answer
  per question. The set may be in pretraining and the 768 px mirror is not the
  official pipeline; 0.829 ANLS is not comparable to leaderboard numbers.
  CORD images are absent.
- Measured artifacts live in [`evaluation/phase0/results/`](evaluation/phase0/results/);
  methodology and provenance are in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).
  Machine-readable provenance and SHA-256 hashes are in
  [`eval_provenance.json`](evaluation/phase0/results/eval_provenance.json),
  guarded by `tests/test_eval_provenance.py`.
- The claim audit recomputes every published pair from committed artifacts:
  `python3 evaluation/phase0/recompute_scores.py` must exit 0.

## Development

```bash
python3 -m pytest tests/ -q                 # 263 passed
python3 -m ruff check tinydoc_vlm/ tests/   # CI-scope lint
python3 evaluation/phase0/recompute_scores.py
node scripts/verify-product.mjs claims
```

Build the SDK:

```bash
cd sdk && python3 -m build
```

The release checklist is in [`docs/RELEASE.md`](docs/RELEASE.md). The system card
is [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

## Repository layout

| Path | What it is |
|---|---|
| `sdk/tinydoc/` | Python SDK: engines, schema, evidence, confidence, CLI |
| `evaluation/phase0/` | Measured SROIE/FUNSD/OCRBench harness + artifacts |
| `evaluation/invoice/` | Synthetic invoice transfer probe + paired tier comparison |
| `evaluation/docvqa/` | DocVQA reading probe (measured; single-reference) |
| `training/` | QLoRA and Kaggle experiment code (historical; tracks closed) |
| `tinydoc_vlm/` | From-scratch 256M model code (retired research artifact) |
| `demo/` | Local Gradio demo + static HF Space card |
| `docs/` | Benchmarks, system card, v3 plan, release checklist |

## Research archive

The original TinyDoc-VLM was a 256M from-scratch model: SigLIP-B/16 vision
encoder + PixelShuffle 3× compressor + SmolLM2-135M decoder. It measured
**0.0% OCRBench** (n=999 scored, 962/999 unique outputs) and is retired from all
performance claims. The 768 retrain had a dead vision tower.

The SmolVLM2-2.2B QLoRA track was also closed: base 0.5357 clean-100 F1, every
clean-100 language-LoRA config 0.535–0.540, vision-LoRA 0.0395 at 5e-5 and
0.4277 at 1e-6. The failure was perception, not JSON formatting.

Read the full evidence and the v3 plan in [`docs/v3_plan.md`](docs/v3_plan.md);
the older decision record is [`docs/pivot_plan.md`](docs/pivot_plan.md).

## Citation

```bibtex
@software{eulogik_tinydoc_2026,
  author = {eulogik},
  title = {TinyDoc: Local-First Grounded Document Extraction},
  year = {2026},
  url = {https://github.com/eulogik/TinyDoc-VLM}
}
```

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## License

Apache 2.0. See [LICENSE](LICENSE) for details.

---

<div align="center">
  <b>Built by <a href="https://eulogik.com">eulogik</a></b> — AI infrastructure for document intelligence.
</div>
