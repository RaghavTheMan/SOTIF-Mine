"""Streaming selective extraction and isolated dual-DB ingestion."""

from sotif_mine.ingest.downloader import (
    NUSCENES_MINI_URL,
    DownloadAuthRequiredError,
    download_archive,
)
from sotif_mine.ingest.extractor import (
    ExtractionSummary,
    extract_selective,
    extract_selective_many,
    should_extract_member,
)
from sotif_mine.ingest.kinematics import compute_channel_kinematics, quaternion_to_yaw
from sotif_mine.ingest.loader import (
    EvalIngestCounts,
    IngestSummary,
    RuntimeIngestCounts,
    ingest_dual_stores,
    ingest_eval_store,
    ingest_runtime_store,
)
from sotif_mine.ingest.pixel_stats import CameraPixelStats, compute_camera_pixel_stats
from sotif_mine.ingest.radar_adapter import (
    RADAR_18_FIELDS,
    FourDRadarAdapterBase,
    NuScenesRadarAdapter,
    RadarAdapter,
    RadarPointBatch,
)
from sotif_mine.ingest.schema import init_eval_schema, init_runtime_schema

__all__ = [
    "CameraPixelStats",
    "DownloadAuthRequiredError",
    "EvalIngestCounts",
    "ExtractionSummary",
    "FourDRadarAdapterBase",
    "IngestSummary",
    "NUSCENES_MINI_URL",
    "NuScenesRadarAdapter",
    "RADAR_18_FIELDS",
    "RadarAdapter",
    "RadarPointBatch",
    "RuntimeIngestCounts",
    "compute_camera_pixel_stats",
    "compute_channel_kinematics",
    "download_archive",
    "extract_selective",
    "extract_selective_many",
    "ingest_dual_stores",
    "ingest_eval_store",
    "ingest_runtime_store",
    "init_eval_schema",
    "init_runtime_schema",
    "quaternion_to_yaw",
    "should_extract_member",
]
