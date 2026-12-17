"""Canonical 6-class COCO <-> nuScenes taxonomy mapping and exclusion masking."""

from __future__ import annotations

CANONICAL_CLASSES: tuple[str, ...] = (
    "pedestrian",
    "bicycle",
    "motorcycle",
    "car",
    "bus",
    "truck",
)

NUSCENES_TO_CANONICAL: dict[str, str] = {
    "human.pedestrian.adult": "pedestrian",
    "human.pedestrian.child": "pedestrian",
    "human.pedestrian.construction_worker": "pedestrian",
    "human.pedestrian.police_officer": "pedestrian",
    "vehicle.bicycle": "bicycle",
    "vehicle.motorcycle": "motorcycle",
    "vehicle.car": "car",
    "vehicle.emergency.police": "car",
    "vehicle.bus.bendy": "bus",
    "vehicle.bus.rigid": "bus",
    "vehicle.truck": "truck",
    "vehicle.construction": "truck",
    "vehicle.trailer": "truck",
    "vehicle.emergency.ambulance": "truck",
}

EXCLUSION_CATEGORIES: frozenset[str] = frozenset(
    {
        "movable_object.barrier",
        "movable_object.trafficcone",
        "movable_object.pushable_pullable",
        "movable_object.debris",
        "static_object.bicycle_rack",
        "human.pedestrian.wheelchair",
        "human.pedestrian.stroller",
        "human.pedestrian.personal_mobility",
        "animal",
    }
)

COCO_TO_CANONICAL: dict[str, str] = {
    "person": "pedestrian",
    "bicycle": "bicycle",
    "motorcycle": "motorcycle",
    "car": "car",
    "bus": "bus",
    "truck": "truck",
}


def map_coco_label(coco_label: str) -> str | None:
    """Map a COCO label string to a canonical overlapping class or `None`."""
    return COCO_TO_CANONICAL.get(coco_label.strip().lower())


def map_nuscenes_category(category_name: str) -> tuple[str | None, bool]:
    """Map a nuScenes category to `(canonical_class, is_exclusion_mask)`.

    Mapped classes return `(canonical_class, False)`. Unmapped physical objects
    (barriers, cones, debris, bicycle racks, wheelchairs, strollers, personal
    mobility, animals, or unknown categories) return `(None, True)` so they are
    excluded from Camera-Miss labels and masked out of Radar-Ghost clutter labels.
    """
    canonical = NUSCENES_TO_CANONICAL.get(category_name)
    if canonical is not None:
        return canonical, False
    return None, True
