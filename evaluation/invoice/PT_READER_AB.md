# Real Portuguese reader A/B — 2B vs 3B (2026-11-30)

**Question:** does Qwen2.5-VL-3B beat Qwen3-VL-2B-Instruct on real Portuguese
phone photos, the way it does on the SROIE clean-100 split?

**Answer:** no. On the frozen seed-43 holdout, 2B is **4.1 points better** in
field accuracy (72.0% vs 67.9%, document-level exact McNemar p=0.049). The two
readers rank in the opposite order on SROIE clean-100 (3B 0.9475 vs 2B 0.9200).
Reader quality is domain-dependent; this is not a universal 2B win.

This is a real-document transfer probe, not an external leaderboard. It covers
five fields on Portuguese consumer receipts/simplified invoices. It is not a
B2B supplier-invoice benchmark.

## Protocol

| | |
|---|---|
| Documents | seed-43 holdout, 100 real phone photos (80 company, 20 personal) |
| Manifest | `evaluation/invoice/manifest_pt_real_holdout100_1400.jsonl` |
| Models | `qwen3-vl:2b-instruct` and `qwen2.5vl:3b`, already installed |
| Prompt | canonical page prompt v1 |
| Input | long side 1400 px, JPEG q92 |
| Context / output | 8192 / 2048 tokens |
| Runner | `evaluation/invoice/run_invoice_pagewise.py` via `scripts/run_pt_probe.sh` |
| Post-processing | preserve-printed-total merge; lone-tax total fallback on (0 triggers) |
| Retries | none; one pass per reader; 2B has 3 error-marked rows (2 hard failures + 1 no-total), all counted as wrong |
| Watchdog | 800 MB free-memory floor |

Both readers saw the identical prepared images, in the same harness, with the
same prompt and settings. The 2B run reproduced the earlier 2B holdout result
exactly (419/582), which is a reproducibility check on the harness.

## Headline

| Reader | Field accuracy | Fully correct | All six | Error rows | Mean latency |
|---|---:|---:|---:|---:|---:|
| **Qwen3-VL-2B-Instruct** | **419/582 = 72.0%** | **22/100** | 15/84 | 3 | 9.2 s |
| Qwen2.5-VL-3B | 395/582 = 67.9% | 13/100 | 8/84 | 0 | 15.3 s |

Paired comparison (3B baseline, 2B candidate):

| Test | Result |
|---|---|
| Field delta | **+4.12 points** |
| 95% CI, document-clustered bootstrap (10,000 reps, seed 42) | **+0.17 to +8.10 points** |
| Field-level exact McNemar | 45 3B-only vs 69 2B-only, **p=0.031** (optimistic; fields cluster) |
| Document-level exact McNemar | 4 3B-only vs 13 2B-only, **p=0.049** (the conservative test) |

The document-level interval and test are the ones to cite. The lower CI bound is
barely above zero and the document test is borderline.

## Per field (2B vs 3B)

| Field | 2B | 3B | Paired p |
|---|---:|---:|---:|
| `tax` | **59/91** | 37/91 | **0.0003** |
| `vendor_name` | **56/95** | 45/95 | 0.052 |
| `invoice_number` | **41/98** | 36/98 | 0.359 |
| `invoice_date` | 91/98 | **93/98** | 0.688 |
| `total` | 76/100 | **84/100** | 0.134 |
| `currency` | 96/100 | **100/100** | 0.125 |

The overall gap is driven by `tax`: 3B returns `0.0` on many receipts where a
printed VAT amount exists, and 2B reads the printed value. 3B is better at
`total` and perfect on `currency`; 2B's three error rows (one unparsed page,
two with no total) are all counted as wrong. The row audit classifies two of
them as hard failures and lists the third as a soft no-total.

## What this means

- **No universal reader.** 2B is better on real Portuguese phone photos; 3B is
  better on the SROIE clean-100 scanned-receipt split (0.9475 vs 0.9200). Do not
  generalize either result to the other domain.
- **The SDK has no router.** `build_engine()` is a static factory; `auto` is 3B
  plus an OCR-regex fallback. The caller chooses the reader. This result does not
  create an automatic domain router.
- **Defaults are unchanged in this commit.** 3B remains the receipt default and
  2B the invoice default. If the product's primary corpus is phone photos, 2B is
  the better receipt reader on this evidence; that is a product decision, not a
  benchmark one.
- **This does not settle B2B invoices.** The pool is consumer receipts and
  simplified invoices from two Portuguese sources.

## What must not be claimed

- "2B is better than 3B" without the domain qualifier.
- "3B is the quality tier" as a universal statement.
- A production-ready reader router.
- Any B2B supplier-invoice accuracy from this probe.

## Artifacts

- `evaluation/invoice/results/rows_invoice_pt_holdout100_1400_ab_2b.jsonl`
- `evaluation/invoice/results/rows_invoice_pt_holdout100_1400_ab_3b.jsonl`
- `evaluation/invoice/results/scores_invoice_pt_holdout100_1400_ab_2b.json`
- `evaluation/invoice/results/scores_invoice_pt_holdout100_1400_ab_3b.json`
- `evaluation/invoice/results/summary_invoice_pt_holdout100_1400_ab_2b.json`
- `evaluation/invoice/results/summary_invoice_pt_holdout100_1400_ab_3b.json`
- `evaluation/invoice/results/audit_invoice_pt_holdout100_1400_ab_2b.json`
- `evaluation/invoice/results/audit_invoice_pt_holdout100_1400_ab_3b.json`
- `evaluation/invoice/results/compare_pt_readers_holdout100_3b_vs_2b.json`

## Reproduce

```bash
export PATH="/opt/homebrew/bin:$PATH"
export TINYDOC_OLLAMA_TIMEOUT=600
MANIFEST=evaluation/invoice/manifest_pt_real_holdout100_1400.jsonl

TINYDOC_MODEL=qwen3-vl:2b-instruct scripts/run_pt_probe.sh \
    pt_holdout100_1400_ab_2b "$MANIFEST" 2048 0
TINYDOC_MODEL=qwen2.5vl:3b scripts/run_pt_probe.sh \
    pt_holdout100_1400_ab_3b "$MANIFEST" 2048 0

for tag in ab_2b ab_3b; do
  python3 evaluation/invoice/preds_from_pagewise_rows.py \
    --rows evaluation/invoice/results/rows_invoice_pt_holdout100_1400_${tag}.jsonl \
    --out evaluation/invoice/results/preds_invoice_pt_holdout100_1400_${tag}_full.json \
    --raw-out evaluation/invoice/results/preds_invoice_pt_holdout100_1400_${tag}_raw.json
  python3 evaluation/invoice/pt_score.py \
    --manifest "$MANIFEST" \
    --preds evaluation/invoice/results/preds_invoice_pt_holdout100_1400_${tag}_full.json \
    --rows evaluation/invoice/results/rows_invoice_pt_holdout100_1400_${tag}.jsonl \
    --scores evaluation/invoice/results/scores_invoice_pt_holdout100_1400_${tag}.json \
    --summary evaluation/invoice/results/summary_invoice_pt_holdout100_1400_${tag}.json
done

for tag in ab_2b ab_3b; do
  allowed=0; [ "$tag" = ab_2b ] && allowed=3
  python3 evaluation/invoice/audit_pt_rows.py \
    --manifest "$MANIFEST" \
    --rows evaluation/invoice/results/rows_invoice_pt_holdout100_1400_${tag}.jsonl \
    --out evaluation/invoice/results/audit_invoice_pt_holdout100_1400_${tag}.json \
    --allow-failed "$allowed"
done

python3 evaluation/invoice/compare_pt_readers.py \
  --baseline evaluation/invoice/results/scores_invoice_pt_holdout100_1400_ab_3b.json \
  --candidate evaluation/invoice/results/scores_invoice_pt_holdout100_1400_ab_2b.json \
  --out evaluation/invoice/results/compare_pt_readers_holdout100_3b_vs_2b.json
```
