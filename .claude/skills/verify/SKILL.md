---
name: verify
description: Safety limits for running SimSteer to check a change on Linux: no game, no virtual device, no wheel, no real user state.
---

# Verify SimSteer

Replay a clip headless (`python -m simsteer --source`, see `docs/SETUP.md`, "Replay a drive headless") and run `scripts/check.sh`.

## Never

- Never open a physical wheel, vJoy or ViGEm device, and never apply force feedback. Do not run
  `tools/ffb_sender.py` or `python -m simsteer.runtime.ffb.bridge --attended`; they need Windows and hardware.
- Never launch the live screen-capture path (plain `python -m simsteer` without `--source`, or `--record`).
- Never read or write the real per-user state dir (`%LOCALAPPDATA%\SimSteer`). Point `SIMSTEER_DATA_DIR` at a
  temp dir for every run.

## If verify cannot run

Say so in the PR with the reason and the step that failed. Never claim "verified". Changes that need a Windows
desktop session, drivers, screen capture, a game or a physical wheel cannot be checked here: list what ran and
name the part left for the owner to test on the Windows host (`scripts/check.ps1`).
