# Neural Network Lab — Controls & Interpretation Guide

## Opening the Lab

- From **Main Menu**: Click **NEURAL NETWORK LAB** (defaults to `LIVE DEMO` inspecting the active champion/genome alongside a live mini-game PiP).
- From **NEAT AI TRAINING LAB**: Click **NN LAB (VIZ)** in the header to inspect the active training population while training continues in the background.

## Controls

- **Data Sources**: `LIVE DEMO`, `TRAINING`, `CHAMPION`, `SAVED`, plus `<` / `>` to cycle genomes and `WATCH IN DEMO` to run an inactive genome in `LIVE AI DEMO`.
- **Camera**:
  - `Mouse Wheel`: Zoom toward cursor
  - `Left-Drag` (on empty canvas): Pan
  - `Z+` / `Z-`: Zoom in/out around center
  - `FIT` / `RESET`: Fit entire topology cleanly in view
  - `CENTER`: Center camera on selected neuron
- **Overlays & Quality**:
  - `PAUSE VIZ` / `RESUME VIZ`: Freeze/unfreeze visual snapshot updates
  - `SIGNALS`: Toggle propagation particles
  - `LABELS`: Toggle node IDs & activation readouts
  - `WEIGHTS`: Toggle numeric edge weights
  - `DISABLED`: Show/hide disabled genome connections
  - `ANIM`: Toggle smooth brightness/camera easing
  - `QUAL`: Cycle `LOW` / `MEDIUM` / `HIGH` (adjusts particle cap, glow layers, and curve smoothness without affecting AI math)

## Interpreting the Visualization

- **Cyan / Blue Edges**: Positive weights (`w > 0.08`) — source activity excites the target neuron.
- **Pink / Red Edges**: Negative weights (`w < -0.08`) — source activity inhibits the target neuron.
- **Muted Slate Edges**: Near-zero weights (`|w| < 0.08`).
- **Line Thickness**: Scaled monotonically (and bounded) by `|weight|`.
- **Output Decision**: In `OutputPanel`, when `Output Activation >= 0.50` (`Threshold`), the controller issues `JUMP`; otherwise `NO JUMP`.
