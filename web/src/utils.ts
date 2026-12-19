import type { ConflictType, ProjectedConflictItem } from "./types";

export const CONFLICT_COLORS: Record<ConflictType, string> = {
  UNMATCHED_RADAR_IN_FRUSTUM: "#f97316", // orange
  UNMATCHED_CAMERA_DETECTION: "#f43f5e", // rose
  CROSS_MODAL_MATCH: "#22d3ee", // cyan
};

export function shortConflictId(conflictId: string | null | undefined): string {
  if (!conflictId) return "—";
  const parts = conflictId.split(":");
  return parts.length > 1 ? parts[parts.length - 1] : conflictId;
}

export function shortToken(tok: string | null | undefined, n = 8): string {
  if (!tok) return "—";
  return tok.slice(0, n);
}

export function fmtNum(
  val: number | null | undefined,
  digits = 2,
  unit = ""
): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "—";
  return `${val.toFixed(digits)}${unit}`;
}

export function badgeClassForLabel(label: string): string {
  switch (label) {
    case "CAMERA_MISS_RADAR_CATCH":
      return "badge badge-orange";
    case "RADAR_GHOST_CLUTTER":
      return "badge badge-amber";
    case "RADAR_MISS_CAMERA_CATCH":
      return "badge badge-rose";
    case "CONSISTENT_AGREEMENT":
      return "badge badge-emerald";
    case "ABSTAIN_INSUFFICIENT_EVIDENCE":
    case "ABSTAIN_RANGE":
    case "ABSTAIN_4D_GUARD":
      return "badge badge-red";
    default:
      return "badge badge-muted";
  }
}

export function friendlyLabel(label: string): string {
  switch (label) {
    case "CAMERA_MISS_RADAR_CATCH":
      return "Camera Miss (Radar Catch)";
    case "RADAR_GHOST_CLUTTER":
      return "Radar Ghost Clutter";
    case "RADAR_MISS_CAMERA_CATCH":
      return "Radar Miss (Camera Catch)";
    case "CONSISTENT_AGREEMENT":
      return "Consistent Agreement";
    case "ABSTAIN_INSUFFICIENT_EVIDENCE":
      return "Abstained";
    case "UNMATCHED_RADAR_IN_FRUSTUM":
      return "Unmatched Radar";
    case "UNMATCHED_CAMERA_DETECTION":
      return "Unmatched Camera";
    case "CROSS_MODAL_MATCH":
      return "Cross-Modal Match";
    default:
      return label.replace(/_/g, " ");
  }
}

export function sortConflictsForTable(
  conflicts: ProjectedConflictItem[],
  primaryConflictId: string | null,
  selectedConflictId: string | null
): ProjectedConflictItem[] {
  const priority = (c: ProjectedConflictItem): number => {
    if (c.conflict_id === selectedConflictId) return -2;
    if (c.conflict_id === primaryConflictId) return -1;
    if (c.conflict_type === "UNMATCHED_RADAR_IN_FRUSTUM") return 0;
    if (c.conflict_type === "UNMATCHED_CAMERA_DETECTION") return 1;
    return 2;
  };
  return [...conflicts].sort((a, b) => {
    const pa = priority(a);
    const pb = priority(b);
    if (pa !== pb) return pa - pb;
    const ra = a.range_m ?? 999;
    const rb = b.range_m ?? 999;
    if (ra !== rb) return ra - rb;
    return a.conflict_id.localeCompare(b.conflict_id);
  });
}

export function normalizeAngle(rad: number): number {
  let a = rad;
  while (a > Math.PI) a -= 2 * Math.PI;
  while (a < -Math.PI) a += 2 * Math.PI;
  return a;
}
