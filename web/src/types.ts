export type ConflictType =
  | "UNMATCHED_RADAR_IN_FRUSTUM"
  | "UNMATCHED_CAMERA_DETECTION"
  | "CROSS_MODAL_MATCH";

export type AttributionLabel =
  | "CAMERA_MISS_RADAR_CATCH"
  | "RADAR_GHOST_CLUTTER"
  | "RADAR_MISS_CAMERA_CATCH"
  | "CONSISTENT_AGREEMENT"
  | "ABSTAIN_INSUFFICIENT_EVIDENCE";

export type AbstentionReason =
  | "NONE"
  | "OUT_OF_CORPUS_OR_NO_EVIDENCE"
  | "LOW_RETRIEVAL_CONFIDENCE"
  | "LOW_VISUAL_QUALITY"
  | "LOW_RADAR_QUALITY"
  | "BEYOND_RELIABLE_RANGE"
  | "HEAVY_OCCLUSION_OR_AMBIGUOUS";

export interface HealthResponse {
  status: "ok";
  sotif_mine_version: string;
  default_version: string;
  available_versions: string[];
  geometry_backend: string;
  ollama_reachable: boolean;
  ollama_url: string;
  vlm_model: string;
  showcase_count: number;
  static_ui_built: boolean;
}

export interface CameraBox2D {
  detection_id: string;
  class_name: string;
  score: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface RadarClusterItem {
  cluster_id: string;
  radar_channel: string;
  u_center: number;
  v_center: number;
  u_min: number;
  v_min: number;
  u_max: number;
  v_max: number;
  depth_m: number;
  range_m: number;
  ego_x: number;
  ego_y: number;
  ego_z: number;
  vx_comp_ego: number;
  vy_comp_ego: number;
  speed_comp_mps: number;
  radial_vel_mps: number;
  mean_rcs: number;
  max_rcs: number;
  cluster_point_count: number;
  valid_point_count: number;
  invalid_point_count: number;
  dominant_dyn_prop: number;
  dominant_invalid_state: number;
  dominant_ambig_state: number;
  linked_conflict_id: string | null;
}

export interface ProjectedConflictItem {
  conflict_id: string;
  conflict_type: ConflictType;
  cluster_id: string | null;
  detection_id: string | null;
  class_name: string | null;
  det_score: number | null;
  u: number;
  v: number;
  roi_x1: number;
  roi_y1: number;
  roi_x2: number;
  roi_y2: number;
  range_m: number | null;
  depth_m: number | null;
  ego_x: number | null;
  ego_y: number | null;
  vx_comp_ego: number | null;
  vy_comp_ego: number | null;
  speed_comp_mps: number | null;
  radial_vel_mps: number | null;
  max_rcs: number | null;
  mean_rcs: number | null;
  cluster_point_count: number | null;
  valid_point_count: number | null;
  invalid_point_count: number | null;
  dominant_invalid_state: number | null;
  dominant_ambig_state: number | null;
  dominant_dyn_prop: number | null;
  nearest_det_dist_px: number | null;
  bearing_rad_ego: number;
}

export interface FrameQualitySignals {
  mean_luma: number;
  glare_ratio: number;
  dark_pixel_ratio: number;
  blur_laplacian: number;
  ego_speed_mps: number;
  ego_yaw_rate_rad_s: number;
  ego_accel_mps2: number;
}

export interface CameraFovGeometry {
  channel: string;
  tx: number;
  ty: number;
  boresight_x: number;
  boresight_y: number;
  boresight_yaw_rad: number;
  hfov_rad: number;
  left_edge_yaw_rad: number;
  right_edge_yaw_rad: number;
}

export interface FrameInspectionPayload {
  sample_data_token: string;
  sample_token: string;
  scene_token: string;
  scene_name: string;
  location: string;
  dataset_version: string;
  channel: string;
  timestamp: number;
  image_width: number;
  image_height: number;
  raw_image_url: string;
  frame_quality: FrameQualitySignals;
  camera_fov: CameraFovGeometry;
  detector_boxes: CameraBox2D[];
  radar_clusters: RadarClusterItem[];
  projected_conflicts: ProjectedConflictItem[];
  selected_conflict_id: string | null;
}

export interface FaithfulnessCheckItem {
  field_name: string;
  cited_value: number | null;
  measured_value: number | null;
  tolerance: number;
  abs_error: number | null;
  status: "matched" | "mismatched" | "fabricated" | "omitted" | "not_applicable";
}

export interface FaithfulnessSummary {
  passed: boolean;
  score: number;
  matched_count: number;
  mismatched_count: number;
  fabricated_count: number;
  missing_core_citation: boolean;
  structured_checks: FaithfulnessCheckItem[];
}

export interface CitedMeasurement {
  range_m: number | null;
  speed_comp_mps: number | null;
  vx_comp_mps: number | null;
  vy_comp_mps: number | null;
  max_rcs_dbsm: number | null;
  u_px: number | null;
  v_px: number | null;
}

export interface InspectorCandidate {
  rank: number;
  sample_data_token: string;
  scene_token: string;
  conflict_id: string;
  conflict_type: ConflictType;
  raw_label: AttributionLabel;
  effective_label: AttributionLabel;
  calibrated_abstained: boolean;
  calibrated_abstention_reasons: AbstentionReason[];
  confidence: number;
  suspected_object_class: string;
  cited_telemetry: CitedMeasurement;
  visual_evidence: string;
  root_cause_summary: string;
  sotif_triggering_condition: string;
  faithfulness: FaithfulnessSummary | null;
  latency_ms: number;
  frame: FrameInspectionPayload;
}

export interface ShowcaseCaseSummary {
  case_id: string;
  title: string;
  badge_label: string;
  category:
    | "camera_miss"
    | "radar_ghost"
    | "radar_miss"
    | "consistent_agreement"
    | "abstain";
  regime: string;
  query_text: string;
  abstained: boolean;
  abstention_reason: AbstentionReason;
  candidate_count: number;
  primary_channel: string | null;
  primary_conflict_id: string | null;
  total_latency_ms: number;
}

export interface QueryPlan {
  original_query?: string;
  query_intent?: string;
  visual_query?: string | null;
  require_telemetry_match?: boolean;
  unsupported_reason?: string | null;
  reasoning?: string;
  telemetry_filter?: Record<string, unknown>;
}

export interface InspectorQueryResponse {
  source: "precomputed_heldout_test" | "live_s4";
  case_id: string | null;
  dataset_version: string;
  query: string;
  regime: string | null;
  model_id: string;
  abstained: boolean;
  abstention_reason: AbstentionReason;
  summary: string;
  query_plan: QueryPlan | null;
  candidates: InspectorCandidate[];
  stage_latencies_ms: Record<string, number>;
  total_latency_ms: number;
}
