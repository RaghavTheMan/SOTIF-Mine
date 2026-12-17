"""Stage 1 SigLIP2 indexing package."""

from sotif_mine.indexing.siglip_indexer import (
    ALLOWED_ROI_CONFLICT_TYPES,
    DEFAULT_MAX_ROIS_PER_FRAME,
    DEFAULT_SIGLIP_MODEL_ID,
    FRAME_VECTORS_TABLE,
    ROI_VECTORS_TABLE,
    GpuSiglipImageEncoder,
    ImageEncoder,
    IndexingSummary,
    compute_conflict_salience,
    crop_roi_image,
    frame_vectors_schema,
    index_siglip_embeddings,
    roi_vectors_schema,
    select_salient_conflicts,
)

__all__ = [
    "ALLOWED_ROI_CONFLICT_TYPES",
    "DEFAULT_MAX_ROIS_PER_FRAME",
    "DEFAULT_SIGLIP_MODEL_ID",
    "FRAME_VECTORS_TABLE",
    "GpuSiglipImageEncoder",
    "ImageEncoder",
    "IndexingSummary",
    "ROI_VECTORS_TABLE",
    "compute_conflict_salience",
    "crop_roi_image",
    "frame_vectors_schema",
    "index_siglip_embeddings",
    "roi_vectors_schema",
    "select_salient_conflicts",
]
