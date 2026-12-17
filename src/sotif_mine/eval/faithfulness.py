"""Deterministic numeric & spatial faithfulness scorer (zero LLM-as-a-judge)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from sotif_mine.agent.schemas import CriticAssessment, MeasuredRadarTelemetry, VerificationPacket

RANGE_TOL_M = 0.2
VELOCITY_TOL_MPS = 0.2
RCS_TOL_DBSM = 0.5
PIXEL_TOL_PX = 5.0

_DIST_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])(-?\d+(?:\.\d+)?)\s*(?:m|meter|meters|metre|metres)(?![A-Za-z0-9_/])",
    re.IGNORECASE,
)
_VEL_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])(-?\d+(?:\.\d+)?)\s*(?:m/s|mps)(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
_RCS_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])(-?\d+(?:\.\d+)?)\s*(?:dBsm|dB)(?![A-Za-z0-9_])",
    re.IGNORECASE,
)


class StructuredFieldCheck(BaseModel):
    """Comparison of one cited structured telemetry field against verifier truth."""

    model_config = ConfigDict(extra="forbid")

    field_name: str
    cited_value: float | None
    measured_value: float | None
    tolerance: float
    abs_error: float | None = None
    status: str  # "matched" | "mismatched" | "fabricated" | "not_cited"


class TextNumericCheck(BaseModel):
    """Verification of one numeric value + physical unit mentioned in free-text output."""

    model_config = ConfigDict(extra="forbid")

    dimension: str  # "distance_m" | "velocity_mps" | "rcs_dbsm"
    raw_match: str
    cited_value: float
    nearest_measured_value: float | None
    tolerance: float
    abs_error: float | None = None
    passed: bool


class FaithfulnessReport(BaseModel):
    """Aggregate deterministic faithfulness score for one critic assessment."""

    model_config = ConfigDict(extra="forbid")

    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    matched_count: int = Field(ge=0)
    mismatched_count: int = Field(ge=0)
    fabricated_count: int = Field(ge=0)
    missing_core_citation: bool = False
    structured_checks: list[StructuredFieldCheck] = Field(default_factory=list)
    text_checks: list[TextNumericCheck] = Field(default_factory=list)
    summary: str


def _collect_reference_values(
    packet: VerificationPacket,
) -> tuple[list[float], list[float], list[float]]:
    """Collect valid ground-truth verifier numbers for text mention verification."""
    dists: list[float] = []
    vels: list[float] = [float(packet.frame_quality.ego_speed_mps)]
    rcs_vals: list[float] = []

    conflicts: list[MeasuredRadarTelemetry] = [packet.target_conflict, *packet.nearby_conflicts]
    for cf in conflicts:
        if cf.range_m is not None:
            dists.append(float(cf.range_m))
        if cf.depth_m is not None:
            dists.append(float(cf.depth_m))
        if cf.ego_x_m is not None:
            dists.append(float(cf.ego_x_m))
        if cf.ego_y_m is not None:
            dists.append(float(cf.ego_y_m))
        for v in (cf.speed_comp_mps, cf.vx_comp_mps, cf.vy_comp_mps, cf.radial_vel_mps):
            if v is not None:
                vels.append(float(v))
        for r in (cf.max_rcs_dbsm, cf.mean_rcs_dbsm):
            if r is not None:
                rcs_vals.append(float(r))

    # When BEYOND_RELIABLE_RANGE abstention is active, citing the 50.0 m cutoff is faithful.
    if "BEYOND_RELIABLE_RANGE" in packet.abstention_triggers:
        dists.append(50.0)

    return dists, vels, rcs_vals


def _check_text_mentions(
    text: str,
    dimension: str,
    pattern: re.Pattern[str],
    ref_values: list[float],
    tolerance: float,
) -> list[TextNumericCheck]:
    checks: list[TextNumericCheck] = []
    for match in pattern.finditer(text):
        cited = float(match.group(1))
        if not ref_values:
            checks.append(
                TextNumericCheck(
                    dimension=dimension,
                    raw_match=match.group(0),
                    cited_value=cited,
                    nearest_measured_value=None,
                    tolerance=tolerance,
                    abs_error=None,
                    passed=False,
                )
            )
            continue

        nearest = min(ref_values, key=lambda ref: abs(ref - cited))
        err = abs(nearest - cited)
        checks.append(
            TextNumericCheck(
                dimension=dimension,
                raw_match=match.group(0),
                cited_value=cited,
                nearest_measured_value=round(nearest, 4),
                tolerance=tolerance,
                abs_error=round(err, 4),
                passed=err <= tolerance,
            )
        )
    return checks


def score_faithfulness(
    critic: CriticAssessment,
    packet: VerificationPacket,
    *,
    range_tol_m: float = RANGE_TOL_M,
    velocity_tol_mps: float = VELOCITY_TOL_MPS,
    rcs_tol_dbsm: float = RCS_TOL_DBSM,
    pixel_tol_px: float = PIXEL_TOL_PX,
    require_core_citation_for_radar: bool = True,
) -> FaithfulnessReport:
    """Deterministically verify critic citations against measured verifier telemetry."""
    tc = packet.target_conflict
    field_specs: tuple[tuple[str, float | None, float | None, float], ...] = (
        ("range_m", critic.cited_telemetry.range_m, tc.range_m, range_tol_m),
        (
            "speed_comp_mps",
            critic.cited_telemetry.speed_comp_mps,
            tc.speed_comp_mps,
            velocity_tol_mps,
        ),
        ("vx_comp_mps", critic.cited_telemetry.vx_comp_mps, tc.vx_comp_mps, velocity_tol_mps),
        ("vy_comp_mps", critic.cited_telemetry.vy_comp_mps, tc.vy_comp_mps, velocity_tol_mps),
        ("max_rcs_dbsm", critic.cited_telemetry.max_rcs_dbsm, tc.max_rcs_dbsm, rcs_tol_dbsm),
        ("u_px", critic.cited_telemetry.u_px, tc.u_px, pixel_tol_px),
        ("v_px", critic.cited_telemetry.v_px, tc.v_px, pixel_tol_px),
    )

    structured_checks: list[StructuredFieldCheck] = []
    matched = 0
    mismatched = 0
    fabricated = 0

    for fname, cited, measured, tol in field_specs:
        if cited is None:
            structured_checks.append(
                StructuredFieldCheck(
                    field_name=fname,
                    cited_value=None,
                    measured_value=measured,
                    tolerance=tol,
                    abs_error=None,
                    status="not_cited",
                )
            )
            continue

        if measured is None:
            fabricated += 1
            structured_checks.append(
                StructuredFieldCheck(
                    field_name=fname,
                    cited_value=cited,
                    measured_value=None,
                    tolerance=tol,
                    abs_error=None,
                    status="fabricated",
                )
            )
            continue

        err = abs(float(cited) - float(measured))
        if err <= tol:
            matched += 1
            status = "matched"
        else:
            mismatched += 1
            status = "mismatched"

        structured_checks.append(
            StructuredFieldCheck(
                field_name=fname,
                cited_value=cited,
                measured_value=measured,
                tolerance=tol,
                abs_error=round(err, 4),
                status=status,
            )
        )

    prose = f"{critic.visual_evidence}\n{critic.root_cause_summary}"
    ref_dists, ref_vels, ref_rcs = _collect_reference_values(packet)
    text_checks: list[TextNumericCheck] = []
    text_checks.extend(_check_text_mentions(prose, "distance_m", _DIST_RE, ref_dists, range_tol_m))
    text_checks.extend(
        _check_text_mentions(prose, "velocity_mps", _VEL_RE, ref_vels, velocity_tol_mps)
    )
    text_checks.extend(_check_text_mentions(prose, "rcs_dbsm", _RCS_RE, ref_rcs, rcs_tol_dbsm))

    for tchk in text_checks:
        if tchk.passed:
            matched += 1
        elif tchk.nearest_measured_value is None:
            fabricated += 1
        else:
            mismatched += 1

    # Require >= 1 faithful core radar citation when radar telemetry exists and non-abstained.
    missing_core = False
    if (
        require_core_citation_for_radar
        and not critic.abstained
        and tc.range_m is not None
    ):
        core_matched = any(
            chk.field_name in {"range_m", "speed_comp_mps", "max_rcs_dbsm"}
            and chk.status == "matched"
            for chk in structured_checks
        )
        if not core_matched:
            missing_core = True

    total_checked = matched + mismatched + fabricated + (1 if missing_core else 0)
    score = (matched / float(total_checked)) if total_checked > 0 else 1.0
    passed = (mismatched == 0) and (fabricated == 0) and (not missing_core)

    summary = (
        f"passed={passed}, matched={matched}, mismatched={mismatched}, "
        f"fabricated={fabricated}, missing_core={missing_core}"
    )
    return FaithfulnessReport(
        passed=passed,
        score=round(score, 4),
        matched_count=matched,
        mismatched_count=mismatched,
        fabricated_count=fabricated,
        missing_core_citation=missing_core,
        structured_checks=structured_checks,
        text_checks=text_checks,
        summary=summary,
    )


def summarize_faithfulness_batch(reports: Sequence[FaithfulnessReport]) -> dict[str, Any]:
    """Compute batch faithfulness pass rate and error totals."""
    if not reports:
        return {
            "count": 0,
            "pass_rate": 0.0,
            "mean_score": 0.0,
            "total_matched": 0,
            "total_mismatched": 0,
            "total_fabricated": 0,
            "missing_core_count": 0,
        }
    n = len(reports)
    return {
        "count": n,
        "pass_rate": round(sum(1 for r in reports if r.passed) / n, 4),
        "mean_score": round(sum(r.score for r in reports) / n, 4),
        "total_matched": sum(r.matched_count for r in reports),
        "total_mismatched": sum(r.mismatched_count for r in reports),
        "total_fabricated": sum(r.fabricated_count for r in reports),
        "missing_core_count": sum(1 for r in reports if r.missing_core_citation),
    }
