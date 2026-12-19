"""Compute Cohen's kappa and blinded oracle precision once a 2nd human annotator exports JSON."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from sotif_mine.eval.spotcheck import _wilson_ci_95


def cohens_kappa(y1: list[str], y2: list[str]) -> float:
    """Compute unweighted Cohen's kappa between two aligned categorical label lists."""
    n = len(y1)
    if n == 0 or len(y2) != n:
        raise ValueError("Label lists must be non-empty and equal length")
    po = sum(1 for a, b in zip(y1, y2, strict=True) if a == b) / float(n)
    c1 = Counter(y1)
    c2 = Counter(y2)
    cats = set(c1.keys()) | set(c2.keys())
    pe = sum((c1[k] / float(n)) * (c2[k] / float(n)) for k in cats)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(po - 1.0) < 1e-12 else 0.0
    return (po - pe) / (1.0 - pe)


def main() -> int:
    parser = argparse.ArgumentParser(description="Score blinded 2nd-annotator JSON vs oracle & R1.")
    parser.add_argument("r2_json", type=Path, help="Exported oracle_spotcheck_50_r2_blinded.json")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("eval/trainval/oracle_spotcheck_manifest.json"),
    )
    parser.add_argument(
        "--r1",
        type=Path,
        default=Path("eval/trainval/oracle_spotcheck_50.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("eval/trainval/oracle_spotcheck_r2_kappa.json"),
    )
    args = parser.parse_args()

    r2 = json.loads(args.r2_json.read_text(encoding="utf-8"))
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    r1 = json.loads(args.r1.read_text(encoding="utf-8"))

    ora_by_id = {str(it["spotcheck_id"]): str(it["oracle_label"]) for it in manifest["items"]}
    r1_by_id = {str(it["spotcheck_id"]): str(it["verdict"]) for it in r1["items"]}
    r2_by_id = {str(it["spotcheck_id"]): str(it["label"]) for it in r2["items"] if it.get("label")}

    common = sorted(k for k in ora_by_id if k in r2_by_id)
    if len(common) != 50:
        raise ValueError(f"Expected 50 labeled R2 items, got {len(common)}")

    # 1) R2 vs Oracle (decided = R2 != UNCERTAIN)
    dec_ids = [k for k in common if r2_by_id[k] != "UNCERTAIN"]
    ora_dec = [ora_by_id[k] for k in dec_ids]
    r2_dec = [r2_by_id[k] for k in dec_ids]
    r2_correct = sum(1 for a, b in zip(ora_dec, r2_dec, strict=True) if a == b)
    r2_prec = r2_correct / float(len(dec_ids)) if dec_ids else 0.0
    r2_strict = r2_correct / float(len(common))
    kappa_r2_vs_ora = cohens_kappa(ora_dec, r2_dec)

    # 2) R1 vs R2 agreement on binary (correct/incorrect/uncertain) derived from oracle
    r1_verdicts = [r1_by_id[k] for k in common]
    r2_verdicts = [
        "uncertain"
        if r2_by_id[k] == "UNCERTAIN"
        else ("correct" if r2_by_id[k] == ora_by_id[k] else "incorrect")
        for k in common
    ]
    kappa_r1_vs_r2_verdict = cohens_kappa(r1_verdicts, r2_verdicts)
    pct_agree_verdict = sum(
        1 for a, b in zip(r1_verdicts, r2_verdicts, strict=True) if a == b
    ) / float(len(common))

    dec_both = [
        i
        for i in range(len(common))
        if r1_verdicts[i] != "uncertain" and r2_verdicts[i] != "uncertain"
    ]
    kappa_dec_both = cohens_kappa(
        [r1_verdicts[i] for i in dec_both],
        [r2_verdicts[i] for i in dec_both],
    )

    out: dict[str, Any] = {
        "n_total": len(common),
        "n_r2_decided": len(dec_ids),
        "n_r2_uncertain": len(common) - len(dec_ids),
        "r2_correct_vs_oracle": r2_correct,
        "r2_decided_precision": round(r2_prec, 4),
        "r2_decided_wilson_95_ci": list(_wilson_ci_95(r2_correct, len(dec_ids))),
        "r2_strict_all_frame_rate": round(r2_strict, 4),
        "r2_strict_wilson_95_ci": list(_wilson_ci_95(r2_correct, len(common))),
        "cohens_kappa_r2_vs_oracle_decided": round(kappa_r2_vs_ora, 4),
        "r1_vs_r2_verdict_percent_agreement": round(pct_agree_verdict, 4),
        "cohens_kappa_r1_vs_r2_3class_verdict": round(kappa_r1_vs_r2_verdict, 4),
        "n_both_decided": len(dec_both),
        "cohens_kappa_r1_vs_r2_both_decided": round(kappa_dec_both, 4),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
