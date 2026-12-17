# STATE.md — Session Handoff

- **Current Phase:** Phase 3 — Milestone Execution Loop
- **Last Completed Milestone:** M0 — Harness & Workspace Bootstrap (`passed`)
- **Next Milestone:** M1 — Streaming Extraction & Isolated Dual-DB Ingestion (`nuScenes-mini`) (pending user approval)
- **Latest Verified Commit:** M0 baseline (`chore(m0): bootstrap workspace, uv python 3.11 env, and persistent memory`, see `git log -1 --oneline`)
- **Verified Environment (Host):**
  - OS: Windows 11 (PowerShell 5.1) + WSL2 (`Ubuntu-24.04`)
  - Python: `3.11.18` via `uv 0.13.13`
  - GPU / PyTorch: `torch 2.11.0+cu128`, `cuda_available: true`, `NVIDIA GeForce RTX 4070` (`11.99 GiB` VRAM, Driver `617.42`)
  - Stores & LLM Runtime: `duckdb 2.0.1`, `lancedb 0.42.1`, `ollama 0.40.23` reachable at `http://127.0.0.1:11434`
  - Frontend / Git: `node v20.17.0`, `git 2.46.0`
- **Key Notes & Carry-Forwards:**
  - `v1.0-trainval_meta.tgz` is already present in workspace root (untouched during M0; will be moved/inspected in M5).
  - M4 carry-forward: benchmark `qwen3-vl:8b` (including `think: false` if supported) vs. `qwen2.5vl:7b` on 10 frames before locking critic VLM.
  - M5 carry-forward: inspect `v1.0-trainval_meta.tgz` first to recommend the 2 best night + rain blob parts.
- **Active Blockers:** None.
- **Next Resume Command:** `uv run sotif doctor` followed by executing Milestone 1 upon user sign-off.
