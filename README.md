# Kolam — Vision-Guided Kolam Drawing Bot & Step-by-Step Guide

An interactive robotics simulation and computer-vision toolkit for analyzing traditional South Indian **Kolam** patterns, guiding users step by step with voice narration, and autonomously drawing Kolam designs on a simulated floor using a differential-drive robot with a bottom-facing camera and Residual PPO reinforcement learning.

---

## Features

- **Kolam Vision Analyzer (`kolam_guide.vision`)**
  - Adaptive binarization, morphological dot (*pulli*) detection, Zhang–Suen skeletonization, and topological graph tracing (`trace_skeleton_graph`) with staircase-pixel pruning and Chaikin corner-preserving smoothing.
  - Geometric primitive decomposition (`LINE`, `ARC`, `LOOP`) and shape classification.
  - Procedural sample generators (`3x3 Kambi Star`, `1-3-5-3-1 Sikku`, `4x4 Lotus`) plus support for custom Kolam photos.
- **Interactive Step-by-Step Guide (`kolam_guide.ui.app`)**
  - Tkinter desktop app that breaks down any Kolam into ordered dot-grid and stroke steps with animated path playback and offline text-to-speech voice guidance (`pyttsx3`), with optional `GEMINI_API_KEY` support.
- **Kolam-Drawing Bot Simulator (`kolam_bot.ui.app`)**
  - Pygame split-screen simulator featuring a differential-drive robot (`KolamBotSim`), flour hopper dispensing, terrain boundary discovery, and a live **Bottom Camera Feed** using optical flow and visual-inertial odometry (`BottomCameraProcessor`).
  - Mission planner & state machine (`MissionController`) with toggleable **Base Pure-Pursuit** controller and **Residual PPO** reinforcement learning policy (`models/kolam_residual_ppo.zip`).

---

## Project Structure

```text
Kolam/
├── kolam_bot/                  # Autonomous Kolam-drawing robot simulator
│   ├── config.py               # Robot and floor configuration dataclasses
│   ├── controller/             # Mission state machine
│   ├── planner/                # Kolam analysis -> robot mission compiler
│   ├── rl/                     # Gymnasium env (KolamDrawEnv) & PPO trainer
│   ├── sim/                    # Floor world, terrain presets, robot physics
│   ├── ui/app.py               # Pygame split-screen simulator UI
│   └── vision/camera_ai.py     # Bottom camera optical flow & VIO processor
├── kolam_guide/                # Kolam vision analysis & step-by-step guide
│   ├── narrator/               # Ordered drawing step builder
│   ├── ui/app.py               # Tkinter desktop guide UI
│   ├── vision/                 # Analyzer, graph tracer, primitives, samples
│   └── voice/speaker.py        # pyttsx3 voice coach
├── models/
│   └── kolam_residual_ppo.zip  # Pretrained Residual PPO checkpoint
├── tests/                      # Unit tests (pytest)
└── requirements.txt
```

---

## Setup

```bash
git clone https://github.com/HoraceHoney/Kolam.git
cd Kolam
python -m venv .venv
```

Activate the virtual environment and install dependencies:

- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  pip install -r requirements.txt
  ```
- **Linux / macOS:**
  ```bash
  source .venv/bin/activate
  pip install -r requirements.txt
  ```

---

## Usage

### 1. Run the Kolam-Drawing Bot Simulator (Pygame)
```bash
python -m kolam_bot.ui.app
```

**Simulator Controls:**
- `SPACE` — Pause / Resume
- `P` — Toggle Base Controller / RL Policy (PPO)
- `T` — Switch Terrain Size
- `1 / 2 / 3` — Switch Sample Kolam
- `O` — Open Custom Kolam Photo
- `F` — Cycle Simulation Speed (`1x–8x`)
- `B` — Toggle Blueprint Guide
- `R` — Reset Mission

### 2. Run the Step-by-Step Kolam Guide (Tkinter)
```bash
python -m kolam_guide.ui.app
```

### 3. Train the Residual PPO Policy
```bash
python -m kolam_bot.rl.train --timesteps 40000 --save-path models/kolam_residual_ppo.zip
```

### 4. Run Tests
```bash
python -m pytest
```
