# Review guide

SimSteer drives sim-racing games with comma.ai's openpilot model and steers through a virtual pad (ViGEm) or
wheel (vJoy), with an optional force feedback bridge to a physical wheel. It must never steer wildly, apply
unbounded force, or corrupt a user's calibration.

Severity tags: **Important** = blocks merge. **Nit** = mention, never blocks. **Pre-existing** = problem already on the base branch; note it, never block this PR for it.

What `scripts/check.sh` enforces is not reviewed here. Review what it cannot see:

## Important
- Wheel force (`simsteer/runtime/ffb/`, `tools/ffb_sender.py`): flag any new path that raises force, skips the cap, opens a wheel without `--attended`, or leaves an effect running on exit or error. Real-wheel behaviour has no test here.
- Steering output (`simsteer/runtime/output/`, `simsteer/runtime/loop.py`): any new code path that writes to a device without going through the engage state (calibration, FPS and telemetry gates, auto-disengage on low FPS) is a bug. `--force-engage` stays dev-only.
- Persistent user state (`simsteer/paths.py`, `simsteer/app/settings.py`, `core/learners/`, wizard flags): never delete or overwrite a user's file without an explicit reset (`R`), and keep the cold-start seeding.
- Online learners close a loop only on a signal independent of what they tune (four earlier auto-tuners ran away; see `docs/TUNING.md`). Camera FOV stays static and manual.
- Model pins (`tools/fetch_model.py`, `simsteer/core/constants.py`, `simsteer/core/model.py`): the openpilot commit, SHA256 pins and slice constants change together with a passing `check_contract`; downloads stay HTTPS and hash-verified.
- Driving capabilities (steering, lateral or longitudinal control, lane change, overtake, roundabouts, exits, junctions, desires, set speed): the PR attaches or links a recorded MP4 of SimSteer engaged and driving that scenario on the pushed head, with head SHA, scenario and clip length in the PR body. No video, or a clip from an older head, a replay or a plot, means no merge. Record it on the Windows host, not in the Linux verify run.
- A bug fix needs a regression test that fails on the base and passes on the head; tests never retry.

## Nit
- Dead code, unused imports or names that restate the type, in code the PR touches.

## Pre-existing
- The legacy `pilot/` package, `debug/` and several `tools/test_*.py` scripts still exist beside `simsteer/`; docs and `RELEASE.md` still reference `pilot/` paths.
- Windows-only behaviour (drivers, capture, hotkeys, overlay, real FFB) has no Linux coverage.
- Report other pre-existing problems as Pre-existing, not Important.

## Rules the reviewer enforces
- "Verified" claims need evidence in the PR body (commands and output from the pushed commit), or a statement of why it could not be checked.
- A PR never changes the checks or rules that judge it (REVIEW.md, merge-gate or check config, CI recipes, test thresholds) to make itself pass.
- No secrets, tokens or credentials in code, logs, fixtures, commits or PR text.
