"""Compute pairwise Cohen's kappa and multi-rater Fleiss' kappa / Krippendorff's alpha.

Supports both a single blinded JSON positional argument (backward-compatible) and full
multi-rater analysis across all `eval/trainval/oracle_spotcheck_blinded_r*.json` files
alongside R1 (`eval/trainval/oracle_spotcheck_50.json`) and the oracle manifest.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from sotif_mine.eval.spotcheck import _wilson_ci_95

CANONICAL_6_LABELS: tuple[str, ...] = (
    "CAMERA_MISS_RADAR_CATCH",
    "RADAR_GHOST_CLUTTER",
    "RADAR_MISS_CAMERA_CATCH",
    "CONSISTENT_AGREEMENT",
    "EXCLUDED_UNMAPPED_OBJECT",
    "UNCERTAIN",
)

ADMISSIBLE_BY_CONFLICT_TYPE: dict[str, frozenset[str]] = {
    "UNMATCHED_RADAR_IN_FRUSTUM": frozenset(
        {"CAMERA_MISS_RADAR_CATCH", "RADAR_GHOST_CLUTTER", "EXCLUDED_UNMAPPED_OBJECT", "UNCERTAIN"}
    ),
    "UNMATCHED_CAMERA_DETECTION": frozenset(
        {"RADAR_MISS_CAMERA_CATCH", "EXCLUDED_UNMAPPED_OBJECT", "UNCERTAIN"}
    ),
    "CROSS_MODAL_MATCH": frozenset(
        {"CONSISTENT_AGREEMENT", "EXCLUDED_UNMAPPED_OBJECT", "UNCERTAIN"}
    ),
}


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


def fleiss_kappa(ratings_matrix: list[list[str]]) -> float:
    """Compute nominal Fleiss' kappa for a fixed number of raters per item (no missing values)."""
    n_items = len(ratings_matrix)
    if n_items == 0:
        raise ValueError("ratings_matrix must be non-empty")
    m = len(ratings_matrix[0])
    if m < 2 or any(len(row) != m for row in ratings_matrix):
        raise ValueError("All items must have the same number of raters (m >= 2)")
    cats = sorted({label for row in ratings_matrix for label in row})
    total_ratings = float(n_items * m)
    p_j = {c: sum(row.count(c) for row in ratings_matrix) / total_ratings for c in cats}
    p_i = [
        (sum(row.count(c) ** 2 for c in cats) - m) / float(m * (m - 1))
        for row in ratings_matrix
    ]
    p_bar = sum(p_i) / float(n_items)
    p_e = sum(prob * prob for prob in p_j.values())
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(p_bar - 1.0) < 1e-12 else 0.0
    return (p_bar - p_e) / (1.0 - p_e)


def krippendorff_alpha_nominal(ratings_matrix: list[list[str | None]]) -> float:
    """Compute nominal Krippendorff's alpha, supporting missing values encoded as None."""
    unit_vals = [[val for val in row if val is not None] for row in ratings_matrix]
    unit_vals = [unit for unit in unit_vals if len(unit) >= 2]
    n_total = sum(len(unit) for unit in unit_vals)
    if n_total < 2:
        raise ValueError("Need at least two paired ratings to compute Krippendorff's alpha")

    do_num = 0.0
    for unit in unit_vals:
        m_u = len(unit)
        counts = Counter(unit)
        disagree_pairs = m_u * m_u - sum(cnt * cnt for cnt in counts.values())
        do_num += disagree_pairs / float(m_u - 1)
    d_o = do_num / float(n_total)

    all_counts = Counter(val for unit in unit_vals for val in unit)
    de_num = n_total * n_total - sum(cnt * cnt for cnt in all_counts.values())
    d_e = de_num / float(n_total * (n_total - 1))
    if abs(d_e) < 1e-12:
        return 1.0 if abs(d_o) < 1e-12 else 0.0
    return 1.0 - (d_o / d_e)


def _derive_verdicts(
    ids: list[str],
    labels_by_id: dict[str, str],
    ora_by_id: dict[str, str],
) -> dict[str, str]:
    return {
        k: (
            "uncertain"
            if labels_by_id[k] == "UNCERTAIN"
            else ("correct" if labels_by_id[k] == ora_by_id[k] else "incorrect")
        )
        for k in ids
    }


def _rater_key_from_path(path: Path) -> str:
    stem = path.stem.lower()
    marker = "_blinded_"
    if marker in stem:
        return stem.split(marker, 1)[1].upper()
    return path.stem.upper()


def _score_blinded_rater(
    *,
    name: str,
    source_path: Path,
    ids: list[str],
    ora_by_id: dict[str, str],
    ctype_by_id: dict[str, str],
    cond_by_id: dict[str, str],
    labels_by_id: dict[str, str],
) -> dict[str, Any]:
    dec_ids = [k for k in ids if labels_by_id[k] != "UNCERTAIN"]
    ora_dec = [ora_by_id[k] for k in dec_ids]
    rat_dec = [labels_by_id[k] for k in dec_ids]
    n_correct = sum(1 for a, b in zip(ora_dec, rat_dec, strict=True) if a == b)
    dec_prec = n_correct / float(len(dec_ids)) if dec_ids else 0.0
    strict_rate = n_correct / float(len(ids))
    kappa_vs_ora_dec = cohens_kappa(ora_dec, rat_dec)

    # Physical admissibility against runtime_conflict_type
    inadmissible_items: list[dict[str, str]] = []
    for k in ids:
        ctype = ctype_by_id[k]
        pred = labels_by_id[k]
        if pred not in ADMISSIBLE_BY_CONFLICT_TYPE[ctype]:
            inadmissible_items.append(
                {
                    "spotcheck_id": k,
                    "runtime_conflict_type": ctype,
                    "oracle_label": ora_by_id[k],
                    "predicted_label": pred,
                }
            )

    per_label: dict[str, Any] = {}
    for lbl in sorted(set(ora_by_id.values())):
        sub = [k for k in ids if ora_by_id[k] == lbl]
        sub_dec = [k for k in sub if labels_by_id[k] != "UNCERTAIN"]
        sub_corr = sum(1 for k in sub_dec if labels_by_id[k] == lbl)
        per_label[lbl] = {
            "total": len(sub),
            "decided": len(sub_dec),
            "uncertain": len(sub) - len(sub_dec),
            "correct": sub_corr,
            "incorrect": len(sub_dec) - sub_corr,
            "decided_precision": round(sub_corr / float(len(sub_dec)), 4) if sub_dec else 0.0,
            "decided_wilson_95_ci": list(_wilson_ci_95(sub_corr, len(sub_dec))),
            "strict_all_frame_rate": round(sub_corr / float(len(sub)), 4) if sub else 0.0,
        }

    per_condition: dict[str, Any] = {}
    for cd in sorted(set(cond_by_id.values())):
        sub = [k for k in ids if cond_by_id[k] == cd]
        sub_dec = [k for k in sub if labels_by_id[k] != "UNCERTAIN"]
        sub_corr = sum(1 for k in sub_dec if labels_by_id[k] == ora_by_id[k])
        per_condition[cd] = {
            "total": len(sub),
            "decided": len(sub_dec),
            "uncertain": len(sub) - len(sub_dec),
            "correct": sub_corr,
            "incorrect": len(sub_dec) - sub_corr,
        }

    confusion: dict[str, dict[str, int]] = {}
    for k in ids:
        o = ora_by_id[k]
        p = labels_by_id[k]
        confusion.setdefault(o, {})
        confusion[o][p] = confusion[o].get(p, 0) + 1

    return {
        "rater": name,
        "source_path": str(source_path),
        "n_total": len(ids),
        "n_decided": len(dec_ids),
        "n_uncertain": len(ids) - len(dec_ids),
        "correct_vs_oracle": n_correct,
        "incorrect_vs_oracle": len(dec_ids) - n_correct,
        "decided_precision": round(dec_prec, 4),
        "decided_wilson_95_ci": list(_wilson_ci_95(n_correct, len(dec_ids))),
        "strict_all_frame_rate": round(strict_rate, 4),
        "strict_wilson_95_ci": list(_wilson_ci_95(n_correct, len(ids))),
        "cohens_kappa_vs_oracle_decided": round(kappa_vs_ora_dec, 4),
        "inadmissible_count": len(inadmissible_items),
        "inadmissible_rate": round(len(inadmissible_items) / float(len(ids)), 4),
        "admissible_rate": round(1.0 - len(inadmissible_items) / float(len(ids)), 4),
        "inadmissible_items": inadmissible_items,
        "label_distribution": dict(sorted(Counter(labels_by_id.values()).items())),
        "per_label": per_label,
        "per_condition": per_condition,
        "confusion_vs_oracle": confusion,
    }


def _compute_single_r2_compat(
    r2_json: Path,
    manifest_path: Path,
    r1_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    r2 = json.loads(r2_json.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    r1 = json.loads(r1_path.read_text(encoding="utf-8"))

    ora_by_id = {str(it["spotcheck_id"]): str(it["oracle_label"]) for it in manifest["items"]}
    r1_by_id = {str(it["spotcheck_id"]): str(it["verdict"]) for it in r1["items"]}
    r2_by_id = {str(it["spotcheck_id"]): str(it["label"]) for it in r2["items"] if it.get("label")}

    common = sorted(k for k in ora_by_id if k in r2_by_id)
    if len(common) != 50:
        raise ValueError(f"Expected 50 labeled R2 items, got {len(common)}")

    dec_ids = [k for k in common if r2_by_id[k] != "UNCERTAIN"]
    ora_dec = [ora_by_id[k] for k in dec_ids]
    r2_dec = [r2_by_id[k] for k in dec_ids]
    r2_correct = sum(1 for a, b in zip(ora_dec, r2_dec, strict=True) if a == b)
    r2_prec = r2_correct / float(len(dec_ids)) if dec_ids else 0.0
    r2_strict = r2_correct / float(len(common))
    kappa_r2_vs_ora = cohens_kappa(ora_dec, r2_dec)

    r1_verdicts = [r1_by_id[k] for k in common]
    r2_verdict_map = _derive_verdicts(common, r2_by_id, ora_by_id)
    r2_verdicts = [r2_verdict_map[k] for k in common]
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
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def compute_multirater_audit(
    *,
    blinded_paths: list[Path],
    manifest_path: Path,
    r1_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    """Compute comprehensive pairwise and multi-rater inter-annotator audit."""
    if not blinded_paths:
        raise ValueError("No blinded annotator JSON files provided.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    r1 = json.loads(r1_path.read_text(encoding="utf-8"))

    ids = sorted(str(it["spotcheck_id"]) for it in manifest["items"])
    ora_by_id = {str(it["spotcheck_id"]): str(it["oracle_label"]) for it in manifest["items"]}
    ctype_by_id = {
        str(it["spotcheck_id"]): str(it["runtime_conflict_type"]) for it in manifest["items"]
    }
    cond_by_id = {str(it["spotcheck_id"]): str(it["condition"]) for it in manifest["items"]}
    r1_verdicts = {str(it["spotcheck_id"]): str(it["verdict"]) for it in r1["items"]}

    r1_correct = sum(1 for k in ids if r1_verdicts[k] == "correct")
    r1_decided = sum(1 for k in ids if r1_verdicts[k] != "uncertain")

    blinded_labels: dict[str, dict[str, str]] = {}
    blinded_verdicts: dict[str, dict[str, str]] = {}
    blinded_reports: dict[str, dict[str, Any]] = {}

    for bp in sorted(blinded_paths):
        rname = _rater_key_from_path(bp)
        payload = json.loads(bp.read_text(encoding="utf-8"))
        labels = {
            str(it["spotcheck_id"]): str(it["label"]) for it in payload["items"] if it.get("label")
        }
        missing = [k for k in ids if k not in labels]
        if missing:
            raise ValueError(f"{bp} missing {len(missing)} items (e.g. {missing[:3]})")
        blinded_labels[rname] = labels
        blinded_verdicts[rname] = _derive_verdicts(ids, labels, ora_by_id)
        blinded_reports[rname] = _score_blinded_rater(
            name=rname,
            source_path=bp,
            ids=ids,
            ora_by_id=ora_by_id,
            ctype_by_id=ctype_by_id,
            cond_by_id=cond_by_id,
            labels_by_id=labels,
        )

    rater_names = sorted(blinded_labels.keys())
    all_verdicts: dict[str, dict[str, str]] = {"R1": r1_verdicts, **blinded_verdicts}
    verdict_rater_names = ["R1", *rater_names]

    # Pairwise Cohen's kappa on derived 3-class verdict and both-decided binary verdict
    pairwise_verdict: dict[str, dict[str, Any]] = {}
    for i, n1 in enumerate(verdict_rater_names):
        for n2 in verdict_rater_names[i + 1 :]:
            v1 = all_verdicts[n1]
            v2 = all_verdicts[n2]
            agree_3 = sum(1 for k in ids if v1[k] == v2[k]) / float(len(ids))
            k_3 = cohens_kappa([v1[k] for k in ids], [v2[k] for k in ids])
            bd = [k for k in ids if v1[k] != "uncertain" and v2[k] != "uncertain"]
            agree_bd = sum(1 for k in bd if v1[k] == v2[k]) / float(len(bd)) if bd else 0.0
            k_bd = cohens_kappa([v1[k] for k in bd], [v2[k] for k in bd]) if bd else 0.0
            pairwise_verdict[f"{n1}_vs_{n2}"] = {
                "n_total": len(ids),
                "three_class_percent_agreement": round(agree_3, 4),
                "three_class_cohens_kappa": round(k_3, 4),
                "n_both_decided": len(bd),
                "both_decided_percent_agreement": round(agree_bd, 4),
                "both_decided_cohens_kappa": round(k_bd, 4),
            }

    # Pairwise Cohen's kappa among blinded raters on raw 6-class and 5-class decided labels
    pairwise_blinded_labels: dict[str, dict[str, Any]] = {}
    for i, n1 in enumerate(rater_names):
        for n2 in rater_names[i + 1 :]:
            l1 = blinded_labels[n1]
            l2 = blinded_labels[n2]
            agree_6 = sum(1 for k in ids if l1[k] == l2[k]) / float(len(ids))
            k_6 = cohens_kappa([l1[k] for k in ids], [l2[k] for k in ids])
            bd = [k for k in ids if l1[k] != "UNCERTAIN" and l2[k] != "UNCERTAIN"]
            agree_5 = sum(1 for k in bd if l1[k] == l2[k]) / float(len(bd)) if bd else 0.0
            k_5 = cohens_kappa([l1[k] for k in bd], [l2[k] for k in bd]) if bd else 0.0
            pairwise_blinded_labels[f"{n1}_vs_{n2}"] = {
                "n_total": len(ids),
                "six_class_percent_agreement": round(agree_6, 4),
                "six_class_cohens_kappa": round(k_6, 4),
                "n_both_decided": len(bd),
                "five_class_decided_percent_agreement": round(agree_5, 4),
                "five_class_decided_cohens_kappa": round(k_5, 4),
            }

    # Multi-rater Fleiss' kappa & Krippendorff's alpha
    m_verdict_3 = [[all_verdicts[n][k] for n in verdict_rater_names] for k in ids]
    m_verdict_bin_miss: list[list[str | None]] = [
        [
            None if all_verdicts[n][k] == "uncertain" else all_verdicts[n][k]
            for n in verdict_rater_names
        ]
        for k in ids
    ]
    m_blinded_6 = [[blinded_labels[n][k] for n in rater_names] for k in ids]
    m_blinded_5_miss = [
        [None if blinded_labels[n][k] == "UNCERTAIN" else blinded_labels[n][k] for n in rater_names]
        for k in ids
    ]
    m_oracle_blinded_6 = [[ora_by_id[k], *(blinded_labels[n][k] for n in rater_names)] for k in ids]
    m_oracle_blinded_5_miss: list[list[str | None]] = [
        [
            ora_by_id[k],
            *(
                None if blinded_labels[n][k] == "UNCERTAIN" else blinded_labels[n][k]
                for n in rater_names
            ),
        ]
        for k in ids
    ]
    m_oracle_blinded_decided = [row for row in m_oracle_blinded_6 if "UNCERTAIN" not in row]

    multirater: dict[str, Any] = {
        "r1_plus_blinded_3class_verdict": {
            "raters": verdict_rater_names,
            "n_items": len(ids),
            "fleiss_kappa": round(fleiss_kappa(m_verdict_3), 4),
            "krippendorff_alpha_nominal": round(krippendorff_alpha_nominal(m_verdict_3), 4),
        },
        "r1_plus_blinded_binary_verdict_uncertain_missing": {
            "raters": verdict_rater_names,
            "n_items": len(ids),
            "krippendorff_alpha_nominal": round(
                krippendorff_alpha_nominal(m_verdict_bin_miss), 4
            ),
        },
        "oracle_plus_blinded_6class": {
            "raters": ["Oracle", *rater_names],
            "n_items": len(ids),
            "fleiss_kappa": round(fleiss_kappa(m_oracle_blinded_6), 4),
            "krippendorff_alpha_nominal": round(
                krippendorff_alpha_nominal(m_oracle_blinded_6), 4
            ),
        },
        "oracle_plus_blinded_5class_uncertain_missing": {
            "raters": ["Oracle", *rater_names],
            "n_items": len(ids),
            "krippendorff_alpha_nominal": round(
                krippendorff_alpha_nominal(m_oracle_blinded_5_miss), 4
            ),
        },
        "oracle_plus_blinded_5class_all_decided": {
            "raters": ["Oracle", *rater_names],
            "n_items": len(m_oracle_blinded_decided),
            "fleiss_kappa": round(fleiss_kappa(m_oracle_blinded_decided), 4),
            "krippendorff_alpha_nominal": round(
                krippendorff_alpha_nominal(m_oracle_blinded_decided), 4
            ),
        },
    }
    if len(rater_names) >= 2:
        multirater["blinded_only_6class"] = {
            "raters": rater_names,
            "n_items": len(ids),
            "fleiss_kappa": round(fleiss_kappa(m_blinded_6), 4),
            "krippendorff_alpha_nominal": round(krippendorff_alpha_nominal(m_blinded_6), 4),
        }
        multirater["blinded_only_5class_uncertain_missing"] = {
            "raters": rater_names,
            "n_items": len(ids),
            "krippendorff_alpha_nominal": round(
                krippendorff_alpha_nominal(m_blinded_5_miss), 4
            ),
        }

    # Consensus & union analysis across blinded raters
    consensus_ids = [
        k
        for k in ids
        if len({blinded_labels[n][k] for n in rater_names}) == 1
        and blinded_labels[rater_names[0]][k] != "UNCERTAIN"
    ]
    consensus_correct = sum(
        1 for k in consensus_ids if blinded_labels[rater_names[0]][k] == ora_by_id[k]
    )
    at_least_one_correct = sum(
        1 for k in ids if any(blinded_labels[n][k] == ora_by_id[k] for n in rater_names)
    )
    r1_incorrect_check = [
        {
            "spotcheck_id": k,
            "oracle_label": ora_by_id[k],
            "blinded_labels": {n: blinded_labels[n][k] for n in rater_names},
        }
        for k in ids
        if r1_verdicts[k] == "incorrect"
    ]

    out: dict[str, Any] = {
        "schema_version": "2.0-multirater",
        "dataset_version": manifest.get("dataset_version", "v1.0-trainval"),
        "n_total": len(ids),
        "protocol_note": (
            "Protocol asymmetry: R1 performed unblinded visual verification with 3D GT overlays "
            "and runtime conflict context (correct/incorrect/uncertain); blinded raters "
            f"({', '.join(rater_names)}) performed 6-class annotation with GT boxes and oracle "
            "metadata strictly stripped (shuffle_seed=2026)."
        ),
        "r1_unblinded_summary": {
            "n_total": len(ids),
            "n_decided": r1_decided,
            "n_uncertain": len(ids) - r1_decided,
            "correct": r1_correct,
            "incorrect": r1_decided - r1_correct,
            "decided_precision": round(r1_correct / float(r1_decided), 4),
            "decided_wilson_95_ci": list(_wilson_ci_95(r1_correct, r1_decided)),
            "strict_all_frame_rate": round(r1_correct / float(len(ids)), 4),
            "strict_wilson_95_ci": list(_wilson_ci_95(r1_correct, len(ids))),
        },
        "blinded_raters": blinded_reports,
        "pairwise_verdict_agreement": pairwise_verdict,
        "pairwise_blinded_label_agreement": pairwise_blinded_labels,
        "multirater_reliability": multirater,
        "blinded_consensus": {
            "raters": rater_names,
            "n_unanimous_decided": len(consensus_ids),
            "correct_vs_oracle": consensus_correct,
            "precision": round(consensus_correct / float(len(consensus_ids)), 4)
            if consensus_ids
            else 0.0,
            "wilson_95_ci": list(_wilson_ci_95(consensus_correct, len(consensus_ids))),
            "at_least_one_matches_oracle_count": at_least_one_correct,
            "at_least_one_matches_oracle_rate": round(at_least_one_correct / float(len(ids)), 4),
        },
        "r1_incorrect_items_cross_check": r1_incorrect_check,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Score blinded human annotator JSON(s) vs oracle and R1."
    )
    parser.add_argument(
        "r2_json",
        nargs="?",
        type=Path,
        default=None,
        help="Optional single blinded JSON for backward-compatible R1-vs-R2 output.",
    )
    parser.add_argument(
        "--blinded-glob",
        type=str,
        default="eval/trainval/oracle_spotcheck_blinded_r*.json",
        help="Glob pattern for multi-rater blinded JSON exports.",
    )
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
        default=Path("eval/trainval/oracle_spotcheck_multirater_audit.json"),
    )
    args = parser.parse_args()

    if args.r2_json is not None:
        out_path = (
            args.output
            if args.output != Path("eval/trainval/oracle_spotcheck_multirater_audit.json")
            else Path("eval/trainval/oracle_spotcheck_r2_kappa.json")
        )
        out = _compute_single_r2_compat(args.r2_json, args.manifest, args.r1, out_path)
    else:
        blinded_paths = sorted(Path(".").glob(args.blinded_glob))
        out = compute_multirater_audit(
            blinded_paths=blinded_paths,
            manifest_path=args.manifest,
            r1_path=args.r1,
            output_path=args.output,
        )

    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
