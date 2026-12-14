"""Game-agnostic driving math: warp, model, postprocess, control, learners.

Ported faithfully from v1 `pilot/`. Keeps the static-knob discipline — only
the steering-rack fit (LiveParams) and the camera pose (LiveCalib) learn
online; FOV / lookahead / authority / anticipation are static. Four
earlier auto-tuners read a signal driven by the value they tuned and ran away.
"""
