# Repository Guidelines

## Project Structure & Module Organization
- `teleop/` hosts the VR streaming stack; entry points `TeleVision.py` and `teleop_hand.py`, hardware adapters under `dynamixel/`, and WebRTC client assets in `webrtc/`.
- `act/` contains the imitation learning pipeline (`policy.py`, `imitate_episodes.py`) and the DETR fork under `act/detr/` (install editable for training).
- `scripts/` bundles maintenance utilities such as `deploy_sim.py`, `plot_action.py`, and `replay_demo.py`.
- `assets/`, `img/`, and `requirements.txt` store static resources and dependency locks; local HTTPS certificates live beside the repo root.

## Environment, Build & Run Commands
- `conda create -n tv python=3.8` and `pip install -r requirements.txt` set up the shared toolchain; run from the repository root.
- `cd act/detr && pip install -e .` makes the detector components importable during training.
- `python teleop/teleop_hand.py` launches the teleoperation demo (requires Isaac Gym and a VR device).
- `python act/imitate_episodes.py --config <path>` trains imitation policies; point configs to saved demos under `act/`.
- `python scripts/deploy_sim.py --config inspire_hand.yml` is the quick smoke test for simulated deployment.

## Coding Style & Naming Conventions
- Follow PEP 8 with four-space indentation, snake_case functions, lower_snake_case modules, and UpperCamelCase classes (`OpenTeleVision`).
- Prefer explicit imports at module tops; keep hardware-specific constants in `teleop/constants_vuer.py`.
- Store certificates and environment YAMLs at the repository root; use `pathlib.Path` helpers instead of manual string concatenation when touching file paths.

## Testing Guidelines
- There is no automated test suite yet; validate contributions by running `python teleop/teleop_active_cam.py` for live streaming changes and replaying demo scripts under `scripts/`.
- For learning changes, log policy losses and run a short evaluation rollout; attach TensorBoard or W&B screenshots to the PR.

## Commit & Pull Request Guidelines
- Use concise, present-tense commit subjects (`Fix active_cam stream freeze`); group related edits into single commits when practical.
- Reference issues with `Closes #ID` in PR descriptions, and document hardware setups, required certificates, and reproduction steps.
- Include short bullet summaries in the PR body, plus screenshots or terminal logs for teleop/VR changes.

## Security & Configuration Tips
- Never commit real certificates or API keys; keep `cert.pem`/`key.pem` self-signed dev copies.
- Store motion-capture recordings and other large binaries in external buckets; link them in documentation instead of adding to git.
