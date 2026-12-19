"""Publication-quality matplotlib plots for Milestone 6 Module A evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from sotif_mine.eval.metrics import CANONICAL_ORACLE_LABELS

_SYSTEM_COLORS: dict[str, str] = {
    "B1": "#64748b",
    "B2": "#f59e0b",
    "B3": "#0ea5e9",
    "S4": "#0f766e",
}

_SYSTEM_LABELS: dict[str, str] = {
    "B1": "B1 Visual-Only",
    "B2": "B2 Telemetry-SQL",
    "B3": "B3 Hybrid Non-Agentic",
    "S4": "S4 Full Agentic",
}

_SHORT_ORACLE_LABELS: dict[str, str] = {
    "CAMERA_MISS_RADAR_CATCH": "Cam Miss",
    "RADAR_GHOST_CLUTTER": "Ghost",
    "RADAR_MISS_CAMERA_CATCH": "Rad Miss",
    "CONSISTENT_AGREEMENT": "Agree",
    "ABSTAIN_INSUFFICIENT_EVIDENCE": "Abstain",
}


def _err_from_ci(metric_block: dict[str, Any]) -> tuple[float, float, float]:
    m = float(metric_block.get("mean", 0.0))
    ci = metric_block.get("ci95") or [m, m]
    lo = max(0.0, m - float(ci[0]))
    hi = max(0.0, float(ci[1]) - m)
    return m, lo, hi


def _plot_tier1_retrieval(summary: dict[str, Any], out_path: Path) -> Path:
    systems = [s for s in ("B1", "B2", "B3", "S4") if s in summary.get("systems", {})]
    regimes = [
        ("overall", "Overall (60)"),
        ("visual_semantic", "Visual-Semantic (20)"),
        ("kinematic_radar", "Kinematic/Radar (20)"),
        ("cross_modal_conflict", "Cross-Modal (20)"),
    ]
    metrics = [("recall@10", "Recall@10"), ("mrr@20", "MRR@20"), ("ap@20", "mAP@20")]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), sharey=True)
    x = np.arange(len(regimes))
    width = 0.8 / max(1, len(systems))

    for ax, (mk, title) in zip(axes, metrics, strict=True):
        for i, sys_name in enumerate(systems):
            ret = summary["systems"][sys_name]["tier1_retrieval"]
            means: list[float] = []
            lo_err: list[float] = []
            hi_err: list[float] = []
            for reg_key, _ in regimes:
                blk = ret["overall"] if reg_key == "overall" else ret["per_regime"][reg_key]
                m, lo, hi = _err_from_ci(blk[mk])
                means.append(m)
                lo_err.append(lo)
                hi_err.append(hi)
            offset = (i - (len(systems) - 1) / 2.0) * width
            ax.bar(
                x + offset,
                means,
                width=width * 0.92,
                color=_SYSTEM_COLORS.get(sys_name, "#334155"),
                label=_SYSTEM_LABELS.get(sys_name, sys_name),
                yerr=np.array([lo_err, hi_err]),
                capsize=2.5,
                error_kw={"elinewidth": 1.0, "ecolor": "#1e293b"},
            )
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in regimes], fontsize=8.5, rotation=14, ha="right")
        ax.set_ylim(0.0, 1.08)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Score (with bootstrap 95% CI)", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(systems), frameon=False, fontsize=9.5)
    fig.suptitle("SOTIF-Mine Tier 1 Retrieval Ablation on Held-Out Test", fontsize=13.5, y=1.02)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_tier2_summary(summary: dict[str, Any], out_path: Path) -> Path:
    systems = [s for s in ("B1", "B2", "B3", "S4") if s in summary.get("systems", {})]
    panels = [
        ("Balanced Attr. F1", "balanced_f1"),
        ("Faithfulness Pass", "faith_pass"),
        ("Non-Fabrication", "non_fab"),
        ("Abstention Acc.", "abs_acc"),
        ("True-Conflict Recall", "cm_rec"),
    ]

    fig, ax = plt.subplots(figsize=(11.5, 4.9))
    x = np.arange(len(panels))
    width = 0.78 / max(1, len(systems))

    for i, sys_name in enumerate(systems):
        sblk = summary["systems"][sys_name]
        bdiag = summary.get("balanced_diagnostic", {}).get(sys_name)
        means: list[float] = []
        lo_err: list[float] = []
        hi_err: list[float] = []

        for _, pkey in panels:
            if pkey == "balanced_f1":
                src = (
                    bdiag["attribution"]["full_coverage_macro_f1"]
                    if bdiag
                    else sblk["tier2_attribution"]["full_coverage_macro_f1"]
                )
            elif pkey == "faith_pass":
                src = (
                    bdiag["faithfulness"]["pass_rate"]
                    if bdiag and bdiag.get("faithfulness", {}).get("count", 0) > 0
                    else sblk["tier2_faithfulness"]["pass_rate"]
                )
            elif pkey == "non_fab":
                src = (
                    bdiag["faithfulness"]["non_fabrication_rate"]
                    if bdiag and bdiag.get("faithfulness", {}).get("count", 0) > 0
                    else sblk["tier2_faithfulness"]["non_fabrication_rate"]
                )
            elif pkey == "abs_acc":
                src = sblk["tier2_abstention"]["accuracy"]
            else:
                src = sblk["tier2_abstention"]["true_conflict_recall"]
            m, lo, hi = _err_from_ci(src)
            means.append(m)
            lo_err.append(lo)
            hi_err.append(hi)

        offset = (i - (len(systems) - 1) / 2.0) * width
        bars = ax.bar(
            x + offset,
            means,
            width=width * 0.92,
            color=_SYSTEM_COLORS.get(sys_name, "#334155"),
            label=_SYSTEM_LABELS.get(sys_name, sys_name),
            yerr=np.array([lo_err, hi_err]),
            capsize=2.5,
            error_kw={"elinewidth": 1.0, "ecolor": "#1e293b"},
        )
        for bar, val in zip(bars, means, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                min(1.03, val + 0.025),
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color="#0f172a",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _ in panels], fontsize=9.5)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Score (with bootstrap 95% CI)", fontsize=10)
    ax.set_title(
        "Tier 2 Attribution, Numeric Faithfulness & Calibrated Abstention (Held-Out Test)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=len(systems), frameon=False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_confusion_matrices(summary: dict[str, Any], out_path: Path) -> Path | None:
    bdiag = summary.get("balanced_diagnostic", {})
    pair = [s for s in ("B1", "S4") if s in bdiag]
    if len(pair) == 0:
        return None

    col_labels = (*CANONICAL_ORACLE_LABELS, "ABSTAIN_INSUFFICIENT_EVIDENCE")
    fig, axes = plt.subplots(1, len(pair), figsize=(6.2 * len(pair), 4.6), squeeze=False)
    axes_flat = axes[0]

    for ax, sys_name in zip(axes_flat, pair, strict=True):
        cm_dict = bdiag[sys_name]["attribution"]["confusion_matrix"]
        mat = np.array(
            [[cm_dict[r][c] for c in col_labels] for r in CANONICAL_ORACLE_LABELS],
            dtype=np.int32,
        )
        im = ax.imshow(mat, cmap="Blues", aspect="auto")
        for r_idx in range(mat.shape[0]):
            for c_idx in range(mat.shape[1]):
                val = int(mat[r_idx, c_idx])
                color = "white" if val > mat.max() * 0.55 and mat.max() > 0 else "#0f172a"
                ax.text(c_idx, r_idx, str(val), ha="center", va="center", color=color, fontsize=10)
        ax.set_xticks(np.arange(len(col_labels)))
        ax.set_xticklabels([_SHORT_ORACLE_LABELS[c] for c in col_labels], fontsize=9)
        ax.set_yticks(np.arange(len(CANONICAL_ORACLE_LABELS)))
        ax.set_yticklabels([_SHORT_ORACLE_LABELS[r] for r in CANONICAL_ORACLE_LABELS], fontsize=9)
        ax.set_xlabel("Predicted Effective Label", fontsize=9.5)
        ax.set_ylabel("Oracle Ground Truth", fontsize=9.5)
        macro_f1 = bdiag[sys_name]["attribution"]["full_coverage_macro_f1"]["mean"]
        adm = bdiag[sys_name]["attribution"]["physically_admissible_rate"]["mean"]
        ax.set_title(
            f"{_SYSTEM_LABELS.get(sys_name, sys_name)}\n"
            f"Macro-F1={macro_f1:.3f} | Admissible={adm:.1%}",
            fontsize=10.5,
            fontweight="bold",
        )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        "Paired Balanced H2 Diagnostic Confusion Matrices (Same Conflict Set)",
        fontsize=12.5,
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_latency_breakdown(summary: dict[str, Any], out_path: Path) -> Path:
    systems = [s for s in ("B1", "B2", "B3", "S4") if s in summary.get("systems", {})]
    stages = [
        ("planner_ms", "Planner", "#f59e0b"),
        ("retrieval_ms", "Retrieval", "#0ea5e9"),
        ("verifier_ms", "Verifier", "#8b5cf6"),
        ("critic_ms", "VLM Critic", "#0f766e"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    x = np.arange(len(systems))
    bottoms = np.zeros(len(systems), dtype=np.float64)
    for sk, slbl, color in stages:
        vals = np.array(
            [
                float(
                    summary["systems"][s]["latency"]["per_stage"]
                    .get(sk, {})
                    .get("mean_ms", 0.0)
                )
                / 1000.0
                for s in systems
            ],
            dtype=np.float64,
        )
        ax1.bar(x, vals, bottom=bottoms, color=color, label=slbl, width=0.58)
        bottoms += vals
    ax1.set_xticks(x)
    ax1.set_xticklabels([_SYSTEM_LABELS.get(s, s) for s in systems], fontsize=8.5, rotation=10)
    ax1.set_ylabel("Mean Latency per Query (s)", fontsize=9.5)
    ax1.set_title("Per-Stage Mean Latency Breakdown", fontsize=11, fontweight="bold")
    ax1.legend(frameon=False, fontsize=8.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    med_vals = [
        float(summary["systems"][s]["latency"]["total"]["median_ms"]) / 1000.0 for s in systems
    ]
    p95_vals = [
        float(summary["systems"][s]["latency"]["total"]["p95_ms"]) / 1000.0 for s in systems
    ]
    w = 0.34
    ax2.bar(x - w / 2, med_vals, width=w, color="#0f766e", label="Median")
    ax2.bar(x + w / 2, p95_vals, width=w, color="#e11d48", label="P95")
    ax2.set_xticks(x)
    ax2.set_xticklabels([_SYSTEM_LABELS.get(s, s) for s in systems], fontsize=8.5, rotation=10)
    ax2.set_ylabel("Total Latency per Query (s)", fontsize=9.5)
    ax2.set_title("Median vs P95 End-to-End Query Latency", fontsize=11, fontweight="bold")
    ax2.legend(frameon=False, fontsize=8.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_dev_schema_ablation(dev_schema_ablation: dict[str, Any], out_path: Path) -> Path | None:
    variants = dev_schema_ablation.get("variants") or []
    if not variants:
        return None
    names = [str(v["name"]) for v in variants]
    adm = [float(v["attribution"]["physically_admissible_rate"]["mean"]) for v in variants]
    raw_f1 = [float(v["attribution"]["raw_pre_abstention_macro_f1"]["mean"]) for v in variants]
    full_f1 = [float(v["attribution"]["full_coverage_macro_f1"]["mean"]) for v in variants]
    faith = [float(v["faithfulness"]["pass_rate"]["mean"]) for v in variants]

    x = np.arange(len(names))
    w = 0.19
    fig, ax = plt.subplots(figsize=(9.2, 4.5))
    series = [
        ("Admissible Label %", adm, "#0ea5e9"),
        ("Raw Macro-F1", raw_f1, "#0f766e"),
        ("Calibrated Macro-F1", full_f1, "#6366f1"),
        ("Faithfulness Pass %", faith, "#f59e0b"),
    ]
    for i, (lbl, vals, col) in enumerate(series):
        bars = ax.bar(x + (i - 1.5) * w, vals, width=w * 0.92, label=lbl, color=col)
        for bar, v in zip(bars, vals, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.015,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Score", fontsize=10)
    ax.set_title(
        "M4 Carry-Forward Dev Ablation: Generic vs Conflict-Specialized Pydantic Schemas",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.legend(ncol=2, frameon=False, fontsize=8.5, loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_eval_plots(
    summary: dict[str, Any],
    output_dir: Path,
    *,
    dev_schema_ablation: dict[str, Any] | None = None,
) -> list[Path]:
    """Generate all Module A evaluation PNG charts into `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    generated.append(_plot_tier1_retrieval(summary, output_dir / "tier1_retrieval_by_regime.png"))
    generated.append(
        _plot_tier2_summary(summary, output_dir / "tier2_attribution_faithfulness_abstention.png")
    )
    cm_path = _plot_confusion_matrices(summary, output_dir / "confusion_matrices_b1_vs_s4.png")
    if cm_path is not None:
        generated.append(cm_path)
    generated.append(_plot_latency_breakdown(summary, output_dir / "latency_breakdown.png"))
    if dev_schema_ablation is not None:
        dev_path = _plot_dev_schema_ablation(
            dev_schema_ablation, output_dir / "dev_schema_ablation.png"
        )
        if dev_path is not None:
            generated.append(dev_path)
    return generated
