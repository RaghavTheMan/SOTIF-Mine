"""Generate blinded 2nd-annotator 50-frame HTML audit sheet (ROI #3)."""

from __future__ import annotations

from sotif_mine.config import resolve_version_paths
from sotif_mine.eval.spotcheck import build_blinded_spotcheck_html


def main() -> int:
    paths = resolve_version_paths("v1.0-trainval")
    res = build_blinded_spotcheck_html(
        manifest_path=paths.eval_dir / "oracle_spotcheck_manifest.json",
        runtime_db_path=paths.runtime_db_path,
        extracted_root=paths.extracted_root,
        output_html_path=paths.eval_dir / "oracle_spotcheck_blinded_r2.html",
        shuffle_seed=2026,
    )
    print(
        f"Wrote blinded 2nd-annotator sheet: {res['output_html_path']} "
        f"({res['item_count']} items, seed={res['shuffle_seed']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
