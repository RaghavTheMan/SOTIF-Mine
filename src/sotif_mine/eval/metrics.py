"""Deterministic Module A evaluation metrics with non-parametric bootstrap 95% CIs."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

CANONICAL_ORACLE_LABELS: tuple[str, ...] = (
    "CAMERA_MISS_RADAR_CATCH",
    "RADAR_GHOST_CLUTTER",
    "RADAR_MISS_CAMERA_CATCH",
    "CONSISTENT_AGREEMENT",
)

ADMISSIBLE_BY_CONFLICT_TYPE: dict[str, frozenset[str]] = {
    "UNMATCHED_RADAR_IN_FRUSTUM": frozenset(
        {
            "CAMERA_MISS_RADAR_CATCH",
            "RADAR_GHOST_CLUTTER",
            "CONSISTENT_AGREEMENT",
            "ABSTAIN_INSUFFICIENT_EVIDENCE",
        }
    ),
    "UNMATCHED_CAMERA_DETECTION": frozenset(
        {
            "RADAR_MISS_CAMERA_CATCH",
            "CONSISTENT_AGREEMENT",
            "ABSTAIN_INSUFFICIENT_EVIDENCE",
        }
    ),
    "CROSS_MODAL_MATCH": frozenset(
        {
            "CONSISTENT_AGREEMENT",
            "ABSTAIN_INSUFFICIENT_EVIDENCE",
        }
    ),
}

RETRIEVAL_REGIMES: tuple[str, ...] = (
    "visual_semantic",
    "kinematic_radar",
    "cross_modal_conflict",
)


def is_label_physically_admissible(conflict_type: str | None, label: str | None) -> bool:
    """Return True if `label` is physically admissible for observable `conflict_type`."""
    if not conflict_type or not label:
        return False
    allowed = ADMISSIBLE_BY_CONFLICT_TYPE.get(conflict_type)
    if allowed is None:
        return False
    return label in allowed


def bootstrap_ci(
    values: Sequence[float],
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute sample mean and non-parametric percentile bootstrap CI."""
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"mean": 0.0, "ci95": [0.0, 0.0], "n": 0}
    mean_val = float(np.mean(arr))
    if n == 1:
        r = round(mean_val, 4)
        return {"mean": r, "ci95": [r, r], "n": 1}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    boot_means = np.mean(arr[idx], axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return {
        "mean": round(mean_val, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "n": n,
    }


def paired_bootstrap_delta(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute paired mean delta `mean(a - b)`, 95% bootstrap CI, and two-sided p-value."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Paired arrays must have equal shape; got {a.shape} vs {b.shape}")
    n = int(a.size)
    if n == 0:
        return {"mean_delta": 0.0, "ci95": [0.0, 0.0], "p_value": 1.0, "n": 0}
    diffs = a - b
    mean_delta = float(np.mean(diffs))
    if n == 1:
        r = round(mean_delta, 4)
        return {"mean_delta": r, "ci95": [r, r], "p_value": 1.0, "n": 1}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    boot_deltas = np.mean(diffs[idx], axis=1)
    lo = float(np.quantile(boot_deltas, alpha / 2.0))
    hi = float(np.quantile(boot_deltas, 1.0 - alpha / 2.0))
    p_pos = float(np.mean(boot_deltas >= 0.0))
    p_neg = float(np.mean(boot_deltas <= 0.0))
    p_val = min(1.0, 2.0 * min(p_pos, p_neg))
    return {
        "mean_delta": round(mean_delta, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "p_value": round(p_val, 4),
        "n": n,
    }


def holm_bonferroni_adjust(p_values: dict[str, float]) -> dict[str, float]:
    """Apply exact step-down Holm-Bonferroni FWER adjustment to a family of p-values."""
    if not p_values:
        return {}
    m = len(p_values)
    ordered = sorted(p_values.items(), key=lambda kv: (float(kv[1]), str(kv[0])))
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank_idx, (key, raw_p) in enumerate(ordered):
        p = max(0.0, min(1.0, float(raw_p)))
        cand = min(1.0, p * float(m - rank_idx))
        running_max = max(running_max, cand)
        adjusted[key] = round(running_max, 4)
    return {k: adjusted[k] for k in p_values}


def scene_clustered_bootstrap_ci(
    records: Sequence[dict[str, Any]],
    value_fn: Callable[[dict[str, Any]], float],
    *,
    scene_key: str = "scene_token",
    n_bootstrap: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute sample mean and scene-clustered percentile bootstrap 95% CI."""
    n_records = len(records)
    if n_records == 0:
        return {"mean": 0.0, "ci95": [0.0, 0.0], "n_records": 0, "n_scenes": 0}

    vals = np.asarray([float(value_fn(r)) for r in records], dtype=np.float64)
    point = float(np.mean(vals))

    by_scene: dict[str, list[float]] = {}
    for r, v in zip(records, vals, strict=True):
        st = str(r.get(scene_key) or "")
        by_scene.setdefault(st, []).append(float(v))
    scene_ids = sorted(by_scene.keys())
    n_scenes = len(scene_ids)
    if n_scenes <= 1:
        r_pt = round(point, 4)
        return {"mean": r_pt, "ci95": [r_pt, r_pt], "n_records": n_records, "n_scenes": n_scenes}

    # Precompute per-scene sum and count for fast vectorized resampling.
    scene_sums = np.asarray([sum(by_scene[s]) for s in scene_ids], dtype=np.float64)
    scene_cnts = np.asarray([len(by_scene[s]) for s in scene_ids], dtype=np.float64)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_scenes, size=(n_bootstrap, n_scenes))
    boot_means = np.sum(scene_sums[idx], axis=1) / np.maximum(np.sum(scene_cnts[idx], axis=1), 1.0)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return {
        "mean": round(point, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "n_records": n_records,
        "n_scenes": n_scenes,
    }


def scene_clustered_bootstrap_macro_f1(
    records: Sequence[dict[str, Any]],
    labels: Sequence[str],
    *,
    pred_key: str = "effective_label",
    scene_key: str = "scene_token",
    n_bootstrap: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute canonical Macro-F1 and scene-clustered percentile bootstrap 95% CI."""
    n_records = len(records)
    if n_records == 0:
        return {"mean": 0.0, "ci95": [0.0, 0.0], "n_records": 0, "n_scenes": 0}

    y_true = [str(r["oracle_label"]) for r in records]
    y_pred = [str(r.get(pred_key) or "ABSTAIN_INSUFFICIENT_EVIDENCE") for r in records]
    _, point = _compute_f1_arrays(y_true, y_pred, labels)

    by_scene: dict[str, list[tuple[str, str]]] = {}
    for r, t, p in zip(records, y_true, y_pred, strict=True):
        st = str(r.get(scene_key) or "")
        by_scene.setdefault(st, []).append((t, p))
    scene_ids = sorted(by_scene.keys())
    n_scenes = len(scene_ids)
    if n_scenes <= 1:
        r_pt = round(point, 4)
        return {"mean": r_pt, "ci95": [r_pt, r_pt], "n_records": n_records, "n_scenes": n_scenes}

    n_lbl = len(labels)
    lbl_to_i = {lbl: i for i, lbl in enumerate(labels)}
    # Per-scene per-class (support, tp, fp) tensors for fast exact cluster resampling.
    sc_sup = np.zeros((n_scenes, n_lbl), dtype=np.int64)
    sc_tp = np.zeros((n_scenes, n_lbl), dtype=np.int64)
    sc_fp = np.zeros((n_scenes, n_lbl), dtype=np.int64)
    for si, sid in enumerate(scene_ids):
        for t, p in by_scene[sid]:
            ti = lbl_to_i.get(t)
            pi = lbl_to_i.get(p)
            if ti is not None:
                sc_sup[si, ti] += 1
                if pi == ti:
                    sc_tp[si, ti] += 1
            if pi is not None and pi != ti:
                sc_fp[si, pi] += 1

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_scenes, size=(n_bootstrap, n_scenes))
    b_sup = np.sum(sc_sup[idx], axis=1)  # (B, L)
    b_tp = np.sum(sc_tp[idx], axis=1)
    b_fp = np.sum(sc_fp[idx], axis=1)

    denom = 2.0 * b_tp + b_fp + (b_sup - b_tp)
    f1_mat = np.where(denom > 0, (2.0 * b_tp) / np.maximum(denom, 1.0), 0.0)
    sup_mask = b_sup > 0
    sup_cnt = np.sum(sup_mask, axis=1)
    boot_vals = np.where(
        sup_cnt > 0,
        np.sum(np.where(sup_mask, f1_mat, 0.0), axis=1) / np.maximum(sup_cnt, 1),
        0.0,
    )
    lo = float(np.quantile(boot_vals, alpha / 2.0))
    hi = float(np.quantile(boot_vals, 1.0 - alpha / 2.0))
    return {
        "mean": round(point, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "n_records": n_records,
        "n_scenes": n_scenes,
    }


def paired_bootstrap_macro_f1_delta(
    y_true: Sequence[str],
    y_pred_a: Sequence[str],
    y_pred_b: Sequence[str],
    labels: Sequence[str],
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute paired Macro-F1 delta `F1(a) - F1(b)`, 95% bootstrap CI, and two-sided p-value."""
    n = len(y_true)
    if n == 0 or len(y_pred_a) != n or len(y_pred_b) != n:
        raise ValueError("y_true, y_pred_a, and y_pred_b must be non-empty and equal length")
    _, f1_a = _compute_f1_arrays(y_true, y_pred_a, labels)
    _, f1_b = _compute_f1_arrays(y_true, y_pred_b, labels)
    mean_delta = f1_a - f1_b
    if n == 1:
        r = round(mean_delta, 4)
        return {
            "f1_a": round(f1_a, 4),
            "f1_b": round(f1_b, 4),
            "mean_delta": r,
            "ci95": [r, r],
            "p_value": 1.0,
            "n": 1,
        }

    n_lbl = len(labels)
    lbl_to_i = {lbl: i for i, lbl in enumerate(labels)}
    yt_idx = np.asarray([lbl_to_i.get(str(t), -1) for t in y_true], dtype=np.int64)
    ya_idx = np.asarray([lbl_to_i.get(str(p), -1) for p in y_pred_a], dtype=np.int64)
    yb_idx = np.asarray([lbl_to_i.get(str(p), -1) for p in y_pred_b], dtype=np.int64)

    rng = np.random.default_rng(seed)
    boot_deltas = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        ts = yt_idx[idx]
        as_ = ya_idx[idx]
        bs_ = yb_idx[idx]
        fa_sum = 0.0
        fb_sum = 0.0
        cnt = 0
        for li in range(n_lbl):
            t_mask = ts == li
            sup = int(np.sum(t_mask))
            if sup == 0:
                continue
            cnt += 1
            pa_mask = as_ == li
            tpa = int(np.sum(t_mask & pa_mask))
            fpa = int(np.sum((~t_mask) & pa_mask))
            da = tpa + fpa + sup
            fa_sum += (2.0 * tpa / float(da)) if da > 0 else 0.0

            pb_mask = bs_ == li
            tpb = int(np.sum(t_mask & pb_mask))
            fpb = int(np.sum((~t_mask) & pb_mask))
            db = tpb + fpb + sup
            fb_sum += (2.0 * tpb / float(db)) if db > 0 else 0.0
        boot_deltas[b] = ((fa_sum - fb_sum) / float(cnt)) if cnt > 0 else 0.0

    lo = float(np.quantile(boot_deltas, alpha / 2.0))
    hi = float(np.quantile(boot_deltas, 1.0 - alpha / 2.0))
    p_pos = float(np.mean(boot_deltas >= 0.0))
    p_neg = float(np.mean(boot_deltas <= 0.0))
    p_val = min(1.0, 2.0 * min(p_pos, p_neg))
    return {
        "f1_a": round(f1_a, 4),
        "f1_b": round(f1_b, 4),
        "mean_delta": round(mean_delta, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "p_value": round(p_val, 4),
        "n": n,
    }


def compute_query_retrieval_metrics(
    retrieved_tokens: Sequence[str],
    gt_tokens: set[str],
    *,
    ks: tuple[int, ...] = (5, 10, 20),
) -> dict[str, float]:
    """Compute capped Recall@k, raw Recall@k, Hit@k, MRR@20, and AP@20 for one query."""
    # Deduplicate preserving rank order.
    deduped: list[str] = []
    seen: set[str] = set()
    for tok in retrieved_tokens:
        if tok not in seen:
            seen.add(tok)
            deduped.append(tok)

    max_k = max(ks) if ks else 20
    top_max = deduped[:max_k]
    n_gt = len(gt_tokens)
    out: dict[str, float] = {"gt_count": float(n_gt), "retrieved_count": float(len(deduped))}

    if n_gt == 0:
        for k in ks:
            out[f"recall@{k}"] = 0.0
            out[f"raw_recall@{k}"] = 0.0
            out[f"hit@{k}"] = 0.0
            out[f"precision@{k}"] = 0.0
        out["mrr@20"] = 0.0
        out["ap@20"] = 0.0
        return out

    for k in ks:
        top_k = top_max[:k]
        hits_k = sum(1 for t in top_k if t in gt_tokens)
        out[f"recall@{k}"] = hits_k / float(min(k, n_gt))
        out[f"raw_recall@{k}"] = hits_k / float(n_gt)
        out[f"hit@{k}"] = 1.0 if hits_k > 0 else 0.0
        out[f"precision@{k}"] = hits_k / float(k)

    # MRR@20
    mrr = 0.0
    for rank, tok in enumerate(top_max[:20], start=1):
        if tok in gt_tokens:
            mrr = 1.0 / float(rank)
            break
    out["mrr@20"] = mrr

    # AP@20 normalized by min(20, |GT|)
    denom = float(min(20, n_gt))
    hits_so_far = 0
    ap_sum = 0.0
    for rank, tok in enumerate(top_max[:20], start=1):
        if tok in gt_tokens:
            hits_so_far += 1
            ap_sum += hits_so_far / float(rank)
    out["ap@20"] = ap_sum / denom
    return out


def aggregate_retrieval_metrics(
    per_query_records: Sequence[dict[str, Any]],
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Aggregate retrieval metrics overall and per answerable regime with 95% CIs."""
    metric_keys = (
        "recall@5",
        "recall@10",
        "recall@20",
        "raw_recall@10",
        "hit@5",
        "hit@10",
        "hit@20",
        "precision@10",
        "mrr@20",
        "ap@20",
    )
    answerable = [
        r for r in per_query_records if not r.get("expected_abstain", False) and r.get("retrieval")
    ]

    def _agg(subset: Sequence[dict[str, Any]], seed_offset: int) -> dict[str, Any]:
        block: dict[str, Any] = {"query_count": len(subset)}
        for i, mk in enumerate(metric_keys):
            vals = [float(r["retrieval"][mk]) for r in subset]
            block[mk] = bootstrap_ci(vals, n_bootstrap=n_bootstrap, seed=seed + seed_offset + i)
        return block

    per_regime: dict[str, Any] = {}
    for r_idx, regime in enumerate(RETRIEVAL_REGIMES):
        sub = [r for r in answerable if r.get("regime") == regime]
        per_regime[regime] = _agg(sub, seed_offset=(r_idx + 1) * 100)

    return {
        "overall": _agg(answerable, seed_offset=0),
        "per_regime": per_regime,
    }


def _compute_f1_arrays(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str],
) -> tuple[dict[str, dict[str, float]], float]:
    per_class: dict[str, dict[str, float]] = {}
    f1s: list[float] = []
    for lbl in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == lbl and p != lbl)
        prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
        support = tp + fn
        per_class[lbl] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "support": support,
        }
        if support > 0:
            f1s.append(f1)
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0
    return per_class, macro_f1


def _bootstrap_macro_f1(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str],
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    n = len(y_true)
    if n == 0:
        return {"mean": 0.0, "ci95": [0.0, 0.0], "n": 0}
    _, point = _compute_f1_arrays(y_true, y_pred, labels)
    if n == 1:
        r = round(point, 4)
        return {"mean": r, "ci95": [r, r], "n": 1}

    rng = np.random.default_rng(seed)
    yt = np.asarray(y_true, dtype=object)
    yp = np.asarray(y_pred, dtype=object)
    boot_vals = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        ys_t = yt[idx]
        ys_p = yp[idx]
        f1s: list[float] = []
        for lbl in labels:
            t_mask = ys_t == lbl
            support = int(np.sum(t_mask))
            if support == 0:
                continue
            p_mask = ys_p == lbl
            tp = int(np.sum(t_mask & p_mask))
            fp = int(np.sum((~t_mask) & p_mask))
            fn = support - tp
            prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
            f1s.append((2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0)
        boot_vals[b] = float(np.mean(f1s)) if f1s else 0.0
    lo = float(np.quantile(boot_vals, 0.025))
    hi = float(np.quantile(boot_vals, 0.975))
    return {"mean": round(point, 4), "ci95": [round(lo, 4), round(hi, 4)], "n": n}


def compute_attribution_metrics(
    records: Sequence[dict[str, Any]],
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute canonical 4-class attribution metrics, admissibility, and confusion matrix."""
    canonical_set = set(CANONICAL_ORACLE_LABELS)
    canon_recs = [r for r in records if r.get("oracle_label") in canonical_set]
    ambig_recs = [r for r in records if r.get("oracle_label") == "AMBIGUOUS_HEAVY_OCCLUSION"]
    excl_recs = [r for r in records if r.get("oracle_label") == "EXCLUDED_UNMAPPED_OBJECT"]

    y_true = [str(r["oracle_label"]) for r in canon_recs]
    y_pred = [str(r.get("effective_label") or "ABSTAIN_INSUFFICIENT_EVIDENCE") for r in canon_recs]
    y_pred_raw = [str(r.get("raw_label") or y_pred[i]) for i, r in enumerate(canon_recs)]

    per_class, _ = _compute_f1_arrays(y_true, y_pred, CANONICAL_ORACLE_LABELS)
    full_macro_f1 = _bootstrap_macro_f1(
        y_true, y_pred, CANONICAL_ORACLE_LABELS, n_bootstrap=n_bootstrap, seed=seed
    )
    raw_macro_f1 = _bootstrap_macro_f1(
        y_true, y_pred_raw, CANONICAL_ORACLE_LABELS, n_bootstrap=n_bootstrap, seed=seed + 17
    )

    answered = [
        (t, p)
        for t, p in zip(y_true, y_pred, strict=True)
        if p != "ABSTAIN_INSUFFICIENT_EVIDENCE"
    ]
    coverage = len(answered) / float(len(canon_recs)) if canon_recs else 0.0
    if answered:
        sel_t = [t for t, _ in answered]
        sel_p = [p for _, p in answered]
        sel_per_class, _ = _compute_f1_arrays(sel_t, sel_p, CANONICAL_ORACLE_LABELS)
        sel_macro_f1 = _bootstrap_macro_f1(
            sel_t, sel_p, CANONICAL_ORACLE_LABELS, n_bootstrap=n_bootstrap, seed=seed + 31
        )
    else:
        sel_per_class = {}
        sel_macro_f1 = {"mean": 0.0, "ci95": [0.0, 0.0], "n": 0}

    # Physical admissibility over ALL scored records with observable conflict_type.
    adm_checks = [
        1.0
        if is_label_physically_admissible(
            r.get("conflict_type"), r.get("raw_label") or r.get("effective_label")
        )
        else 0.0
        for r in records
        if r.get("conflict_type")
    ]
    admissible_rate = bootstrap_ci(adm_checks, n_bootstrap=n_bootstrap, seed=seed + 47)

    # Confusion matrix (rows = true canonical, cols = canonical + ABSTAIN)
    col_labels = (*CANONICAL_ORACLE_LABELS, "ABSTAIN_INSUFFICIENT_EVIDENCE")
    confusion: dict[str, dict[str, int]] = {
        row_lbl: {col_lbl: 0 for col_lbl in col_labels} for row_lbl in CANONICAL_ORACLE_LABELS
    }
    for t, p in zip(y_true, y_pred, strict=True):
        col = p if p in confusion[t] else "ABSTAIN_INSUFFICIENT_EVIDENCE"
        confusion[t][col] += 1

    ambig_abstain_flags = [
        1.0
        if (
            r.get("calibrated_abstained")
            or r.get("effective_label") == "ABSTAIN_INSUFFICIENT_EVIDENCE"
        )
        else 0.0
        for r in ambig_recs
    ]
    ambig_abstain_rate = bootstrap_ci(
        ambig_abstain_flags, n_bootstrap=n_bootstrap, seed=seed + 61
    )

    acc_flags = [1.0 if t == p else 0.0 for t, p in zip(y_true, y_pred, strict=True)]
    accuracy = bootstrap_ci(acc_flags, n_bootstrap=n_bootstrap, seed=seed + 79)

    return {
        "total_records": len(records),
        "canonical_count": len(canon_recs),
        "ambiguous_count": len(ambig_recs),
        "excluded_unmapped_count": len(excl_recs),
        "full_coverage_macro_f1": full_macro_f1,
        "raw_pre_abstention_macro_f1": raw_macro_f1,
        "selective_macro_f1": sel_macro_f1,
        "coverage": round(coverage, 4),
        "accuracy": accuracy,
        "physically_admissible_rate": admissible_rate,
        "ambiguous_abstention_rate": ambig_abstain_rate,
        "per_class": per_class,
        "selective_per_class": sel_per_class,
        "confusion_matrix": confusion,
    }


def compute_abstention_metrics(
    query_records: Sequence[dict[str, Any]],
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute query-level abstention metrics over answerable and abstention regimes."""
    if not query_records:
        return {
            "total_queries": 0,
            "accuracy": {"mean": 0.0, "ci95": [0.0, 0.0], "n": 0},
            "precision": 0.0,
            "recall": {"mean": 0.0, "ci95": [0.0, 0.0], "n": 0},
            "f1": 0.0,
            "false_abstention_rate": {"mean": 0.0, "ci95": [0.0, 0.0], "n": 0},
            "true_conflict_recall": {"mean": 0.0, "ci95": [0.0, 0.0], "n": 0},
            "reason_match_rate": {"mean": 0.0, "ci95": [0.0, 0.0], "n": 0},
        }

    correct_flags: list[float] = []
    tp = fp = fn = tn = 0
    abs_recall_flags: list[float] = []
    ans_false_abs_flags: list[float] = []
    cm_kept_flags: list[float] = []
    reason_match_flags: list[float] = []

    for r in query_records:
        exp = bool(r.get("expected_abstain", False))
        pred = bool(r.get("abstained", False))
        correct_flags.append(1.0 if exp == pred else 0.0)
        if exp and pred:
            tp += 1
        elif (not exp) and pred:
            fp += 1
        elif exp and (not pred):
            fn += 1
        else:
            tn += 1

        if exp:
            abs_recall_flags.append(1.0 if pred else 0.0)
            exp_reasons = set(r.get("expected_abstention_reasons") or [])
            pred_reasons = set(r.get("observed_abstention_reasons") or [])
            if r.get("abstention_reason") and r.get("abstention_reason") != "NONE":
                pred_reasons.add(str(r["abstention_reason"]))
            reason_match_flags.append(
                1.0 if (pred and (not exp_reasons or bool(exp_reasons & pred_reasons))) else 0.0
            )
        else:
            ans_false_abs_flags.append(1.0 if pred else 0.0)
            if r.get("regime") == "cross_modal_conflict":
                cm_kept_flags.append(0.0 if pred else 1.0)

    prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0

    return {
        "total_queries": len(query_records),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "accuracy": bootstrap_ci(correct_flags, n_bootstrap=n_bootstrap, seed=seed),
        "precision": round(prec, 4),
        "recall": bootstrap_ci(abs_recall_flags, n_bootstrap=n_bootstrap, seed=seed + 11),
        "f1": round(f1, 4),
        "false_abstention_rate": bootstrap_ci(
            ans_false_abs_flags, n_bootstrap=n_bootstrap, seed=seed + 23
        ),
        "true_conflict_recall": bootstrap_ci(
            cm_kept_flags, n_bootstrap=n_bootstrap, seed=seed + 37
        ),
        "reason_match_rate": bootstrap_ci(
            reason_match_flags, n_bootstrap=n_bootstrap, seed=seed + 53
        ),
    }


def compute_faithfulness_metrics(
    records: Sequence[dict[str, Any]],
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Aggregate deterministic numeric & spatial faithfulness across candidate records."""
    scored = [r["faithfulness"] for r in records if r.get("faithfulness") is not None]
    if not scored:
        return {
            "count": 0,
            "pass_rate": {"mean": 0.0, "ci95": [0.0, 0.0], "n": 0},
            "non_fabrication_rate": {"mean": 0.0, "ci95": [0.0, 0.0], "n": 0},
            "mean_score": {"mean": 0.0, "ci95": [0.0, 0.0], "n": 0},
            "total_matched": 0,
            "total_mismatched": 0,
            "total_fabricated": 0,
            "missing_core_count": 0,
        }

    pass_flags = [1.0 if bool(f.get("passed")) else 0.0 for f in scored]
    non_fab_flags = [
        1.0
        if (int(f.get("mismatched_count", 0)) == 0 and int(f.get("fabricated_count", 0)) == 0)
        else 0.0
        for f in scored
    ]
    scores = [float(f.get("score", 0.0)) for f in scored]

    return {
        "count": len(scored),
        "pass_rate": bootstrap_ci(pass_flags, n_bootstrap=n_bootstrap, seed=seed),
        "non_fabrication_rate": bootstrap_ci(
            non_fab_flags, n_bootstrap=n_bootstrap, seed=seed + 13
        ),
        "mean_score": bootstrap_ci(scores, n_bootstrap=n_bootstrap, seed=seed + 29),
        "total_matched": sum(int(f.get("matched_count", 0)) for f in scored),
        "total_mismatched": sum(int(f.get("mismatched_count", 0)) for f in scored),
        "total_fabricated": sum(int(f.get("fabricated_count", 0)) for f in scored),
        "missing_core_count": sum(1 for f in scored if bool(f.get("missing_core_citation"))),
    }


def _latency_summary(vals: Sequence[float]) -> dict[str, float]:
    if not vals:
        return {"mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "n": 0}
    arr = np.asarray(vals, dtype=np.float64)
    p95 = float(np.quantile(arr, 0.95))
    return {
        "mean_ms": round(float(np.mean(arr)), 2),
        "median_ms": round(float(np.median(arr)), 2),
        "p95_ms": round(p95, 2) if math.isfinite(p95) else 0.0,
        "n": int(arr.size),
    }


def compute_latency_metrics(query_records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute total and per-stage latency summary (mean, median, p95)."""
    totals = [float(r["total_latency_ms"]) for r in query_records if "total_latency_ms" in r]
    stage_keys = ("planner_ms", "retrieval_ms", "verifier_ms", "critic_ms")
    per_stage: dict[str, dict[str, float]] = {}
    for sk in stage_keys:
        svals = [
            float(r["stage_latencies_ms"][sk])
            for r in query_records
            if isinstance(r.get("stage_latencies_ms"), dict) and sk in r["stage_latencies_ms"]
        ]
        if svals:
            per_stage[sk] = _latency_summary(svals)
    return {"total": _latency_summary(totals), "per_stage": per_stage}
