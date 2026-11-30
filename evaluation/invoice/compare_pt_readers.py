#!/usr/bin/env python3
"""Paired comparison of two readers scored on the same frozen PT probe.

Both score files must come from the same manifest, prompt version, resolution,
and post-processing. The script reports point estimates, an exact McNemar test
on field correctness, the conservative document-level McNemar test on
fully-correct documents, and a document-clustered bootstrap interval for the
field-accuracy difference.

Field-level McNemar treats fields as independent and is optimistic because
fields cluster within documents; cite the document-level test for a claim that
a reader is better.

Usage:
    python evaluation/invoice/compare_pt_readers.py \
        --baseline evaluation/invoice/results/scores_invoice_pt_holdout100_ab_3b.json \
        --candidate evaluation/invoice/results/scores_invoice_pt_holdout100_ab_2b.json \
        --out evaluation/invoice/results/compare_pt_readers_holdout100.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


def exact_mcnemar(b: int, c: int) -> float:
    """Two-sided exact binomial test for discordant pairs (p=0.5)."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def load_scores(path: Path) -> tuple[dict, dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    docs = {doc["doc_id"]: doc for doc in data["documents"]}
    if len(docs) != len(data["documents"]):
        raise SystemExit(f"duplicate doc ids in {path}")
    return data, docs


def doc_counts(doc: dict) -> tuple[int, int, bool | None]:
    fields = doc.get("fields") or {}
    correct = sum(1 for row in fields.values() if row.get("correct") is True)
    scored = len(fields)
    fully = doc.get("fully_correct")
    if fully is None and scored:
        fully = correct == scored
    return correct, scored, fully


def bootstrap_delta(
    pairs: list[tuple[int, int, int, int]], reps: int, seed: int
) -> tuple[float, float]:
    """Percentile CI for candidate field accuracy minus baseline, by document."""
    rng = random.Random(seed)
    n = len(pairs)
    deltas = []
    for _ in range(reps):
        base_correct = base_scored = cand_correct = cand_scored = 0
        for _ in range(n):
            bc, bs, cc, cs = pairs[rng.randrange(n)]
            base_correct += bc
            base_scored += bs
            cand_correct += cc
            cand_scored += cs
        if base_scored and cand_scored:
            deltas.append(cand_correct / cand_scored - base_correct / base_scored)
    if not deltas:
        return 0.0, 0.0
    deltas.sort()
    lo = deltas[int(0.025 * (len(deltas) - 1))]
    hi = deltas[int(0.975 * (len(deltas) - 1))]
    return lo, hi


def paired_table(rows: list[tuple[bool, bool]]) -> dict:
    both = sum(1 for a, b in rows if a and b)
    a_only = sum(1 for a, b in rows if a and not b)
    b_only = sum(1 for a, b in rows if b and not a)
    neither = sum(1 for a, b in rows if not a and not b)
    return {
        "both_correct": both,
        "baseline_only": a_only,
        "candidate_only": b_only,
        "neither_correct": neither,
        "discordant": a_only + b_only,
        "p_exact_mcnemar": exact_mcnemar(a_only, b_only),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", required=True, type=Path)
    ap.add_argument("--candidate", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--reps", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    base_data, base_docs = load_scores(args.baseline)
    cand_data, cand_docs = load_scores(args.candidate)
    if set(base_docs) != set(cand_docs):
        missing = sorted(set(base_docs) ^ set(cand_docs))[:5]
        raise SystemExit(f"score files cover different documents, e.g. {missing}")

    doc_ids = sorted(base_docs)
    field_rows: list[tuple[bool, bool]] = []
    doc_rows: list[tuple[bool, bool]] = []
    doc_pairs: list[tuple[int, int, int, int]] = []
    per_field: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
    base_correct = base_scored = cand_correct = cand_scored = 0
    base_full = cand_full = full_scored = 0

    for doc_id in doc_ids:
        base = base_docs[doc_id]
        cand = cand_docs[doc_id]
        b_correct, b_scored, b_fully = doc_counts(base)
        c_correct, c_scored, c_fully = doc_counts(cand)
        base_correct += b_correct
        base_scored += b_scored
        cand_correct += c_correct
        cand_scored += c_scored
        doc_pairs.append((b_correct, b_scored, c_correct, c_scored))

        if b_fully is not None and c_fully is not None:
            full_scored += 1
            base_full += int(bool(b_fully))
            cand_full += int(bool(c_fully))
            doc_rows.append((bool(b_fully), bool(c_fully)))

        base_fields = base.get("fields") or {}
        cand_fields = cand.get("fields") or {}
        if set(base_fields) != set(cand_fields):
            raise SystemExit(f"field sets differ for {doc_id}")
        for name in sorted(base_fields):
            pair = (
                base_fields[name].get("correct") is True,
                cand_fields[name].get("correct") is True,
            )
            field_rows.append(pair)
            per_field[name].append(pair)

    base_acc = base_correct / base_scored if base_scored else 0.0
    cand_acc = cand_correct / cand_scored if cand_scored else 0.0
    lo, hi = bootstrap_delta(doc_pairs, args.reps, args.seed)

    payload = {
        "meta": {
            "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "baseline": {
                "path": str(args.baseline),
                "system": (base_data.get("meta") or {}).get("system"),
                "run_date": (base_data.get("meta") or {}).get("run_date"),
            },
            "candidate": {
                "path": str(args.candidate),
                "system": (cand_data.get("meta") or {}).get("system"),
                "run_date": (cand_data.get("meta") or {}).get("run_date"),
            },
            "n_docs": len(doc_ids),
            "n_docs_fully_scored": full_scored,
            "bootstrap": {"reps": args.reps, "seed": args.seed, "unit": "document"},
        },
        "summary": {
            "baseline": {
                "field_correct": base_correct,
                "field_scored": base_scored,
                "field_accuracy": base_acc,
                "fully_correct": base_full,
                "fully_correct_rate": base_full / full_scored if full_scored else None,
            },
            "candidate": {
                "field_correct": cand_correct,
                "field_scored": cand_scored,
                "field_accuracy": cand_acc,
                "fully_correct": cand_full,
                "fully_correct_rate": cand_full / full_scored if full_scored else None,
            },
            "delta_field_accuracy": cand_acc - base_acc,
            "delta_field_accuracy_ci95_doc_bootstrap": [lo, hi],
        },
        "paired_fields": paired_table(field_rows),
        "paired_documents": paired_table(doc_rows),
        "per_field": {
            name: {
                **paired_table(rows),
                "baseline_correct": sum(1 for a, _ in rows if a),
                "candidate_correct": sum(1 for _, b in rows if b),
                "scored": len(rows),
            }
            for name, rows in sorted(per_field.items())
        },
        "caveats": [
            (
                "Real Portuguese consumer receipts/simplified invoices (seed-43 holdout, "
                "five-field subset), not an external leaderboard or B2B supplier invoices."
            ),
            (
                "Field-level McNemar treats fields as independent and is optimistic; "
                "cite the document-level test for a reader claim."
            ),
            "The bootstrap interval resamples documents, respecting field clustering.",
            (
                "Both readers must share the manifest, prompt version, resolution, and "
                "post-processing; this script does not verify those settings."
            ),
        ],
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"baseline {base_correct}/{base_scored} ({base_acc:.4f}) "
        f"candidate {cand_correct}/{cand_scored} ({cand_acc:.4f}) "
        f"delta {cand_acc - base_acc:+.4f} "
        f"CI [{lo:+.4f}, {hi:+.4f}] "
        f"field p={payload['paired_fields']['p_exact_mcnemar']:.5f} "
        f"doc p={payload['paired_documents']['p_exact_mcnemar']:.5f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
