<p align="center">
  <img src="assets/bot_active_draw.png" alt="Kolam Autonomous Drawing Bot Simulator" width="680" />
</p>

# Kolam

![Python](https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white)
![Gymnasium](https://img.shields.io/badge/Gymnasium-RL%20Env-0081A5)
![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-Residual%20PPO-F5B700)
![Pygame](https://img.shields.io/badge/Pygame-Simulator-4ADE80)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

**Presentation Deck:** [Kolam_Presentation.pptx](Kolam_Presentation.pptx) | **Desktop Launcher:** [Kolam.bat](Kolam.bat) / [Kolam.pyw](Kolam.pyw) | **RL Checkpoint:** [`models/kolam_residual_ppo.zip`](models/kolam_residual_ppo.zip)

**Vision-Guided Kolam Step-by-Step Assistant & Autonomous Floor-Drawing Robot Simulator**

**Kolam** bridges traditional South Indian geometric floor art (*Pulli* and *Sikku* Kolam) with **Computer Vision**, **Visual-Inertial Odometry (VIO)**, and **Reinforcement Learning**. Given any Kolam photo or procedural pattern, it extracts the dot grid and continuous stroke topology, teaches humans how to draw it step by step with voice narration, and compiles the same pattern into an autonomous floor-drawing mission for a simulated differential-drive robot.

---

## Project Information

### Project Title
**Kolam — Vision-Guided Kolam Step-by-Step Assistant & Autonomous Drawing Bot Simulator**

### Industry / Domain Name
**Robotics Simulation, Computer Vision & Cultural AI Preservation**

### Problem Statement
Traditional South Indian Kolam designs rely on precise dot grids (*pulli*) and continuous looping strokes (*sikku* / *kambi*). Beginners struggle to reverse-engineer the underlying dot layout and stroke sequence from a finished image. Meanwhile, automating physical floor drawing requires more than replaying raw coordinates: an autonomous robot must discover safe floor boundaries, monitor visual odometry drift from a downward-facing camera, manage rice-flour dispensing, and trace tight curves smoothly without straying off-path.

### Proposed Solution & Technical Focus
Kolam unifies two desktop applications around a shared computer-vision and geometry pipeline:

- **Adaptive Vision & Graph Tracing (`kolam_guide.vision`):** Separates *pulli* dots and strokes via adaptive binarization, Zhang–Suen skeletonization, topological graph tracing (`trace_skeleton_graph`), staircase-pixel pruning, and Chaikin corner-preserving smoothing.
- **Primitive Decomposition:** Classifies extracted strokes into `LINE`, `ARC`, and `LOOP` primitives for clean ordering.
- **Interactive Teaching Guide (`kolam_guide.ui.app`):** Breaks any Kolam into numbered dot-grid and stroke steps with animated playback and offline text-to-speech (`pyttsx3`).
- **Autonomous Bot Simulator (`kolam_bot.ui.app`):** Compiles the analyzed Kolam into a differential-drive mission (`MissionController`) with autonomous boundary discovery (`EXPLORE_SURFACE`), optical-flow VIO (`BottomCameraProcessor`), and hybrid **Base Pure-Pursuit + Residual PPO** control.

---

## Pattern Dataset & Simulation Architecture

### Built-In Pattern Generators & Custom Inputs
| No. | Pattern Name | Type | Description |
|---:|---|---|---|
| 1 | `3x3 Kambi Star` | Procedural Sample | Classic 9-dot grid with interlocking oval loops and outer diamond frame |
| 2 | `1-3-5-3-1 Sikku` | Procedural Sample | Diamond-arranged 13-dot *sikku* pattern with continuous looping curves |
| 3 | `4x4 Lotus` | Procedural Sample | 16-dot symmetric lotus geometry |
| 4 | Custom Photo (`O`) | User Upload | Any `.png` / `.jpg` Kolam photo with polarity inversion and optional Gemini Vision support |

### Robot, Floor & RL Environment Specifications
- **Robot Kinematics (`BotConfig` in `kolam_bot/config.py`):**
  - Differential-drive chassis: `wheel_base_m = 0.22 m`, `radius_m = 0.14 m`
  - Velocity limits: `max_linear_speed = 0.36 m/s`, `max_angular_speed = 2.6 rad/s`
  - Center-mounted flour nozzle (`nozzle_offset_x_m = 0.0`) with `flour_capacity_g = 250.0 g`
  - Front-bottom camera (`camera_offset_x_m = 0.06 m`, `camera_fov_m = 0.24 m`, `160 x 160 px`)
- **Floor World (`FloorConfig`):** `1.8 m x 1.8 m` workspace (`400 px/m` in UI, `200 px/m` in RL training)
- **RL Environment (`KolamDrawEnv` in `kolam_bot/rl/env.py`):**
  - **Observation Space (`14-D` continuous `Box`):** Local target lookahead deltas (`dx0, dy0, dx1, dy1, dx2, dy2`), heading error (`sin`, `cos`), normalized linear/angular velocities, nozzle state, `edge_ahead`, `on_drawable`, and remaining flour ratio
  - **Action Space (`2-D` continuous `Box` in `[-1, 1]`):** Residual linear and angular velocity adjustments layered on top of the deterministic Pure-Pursuit controller
  - **Evaluation Metric (`compute_picture_match_dice`):** Dice / F1 similarity in `[0, 1]` between deposited rice flour and the target Kolam mask

---

## Core Features

- **Kolam Vision Analyzer (`kolam_guide.vision`):** Adaptive thresholding, morphological dot (*pulli*) detection, Zhang–Suen skeletonization (`scikit-image`), and graph tracing with Chaikin smoothing.
- **Step-by-Step Guide & Voice Coach (`kolam_guide.ui.app`):** Tkinter desktop app with numbered dot placement, animated stroke playback, speed/opacity sliders, and offline `pyttsx3` voice narration (`kolam_guide/voice/speaker.py`), plus optional `GEMINI_API_KEY` support.
- **Autonomous Terrain Discovery (`EXPLORE_SURFACE`):** Before drawing, the robot sweeps the floor perimeter to map safe boundaries and automatically scales the Kolam (`Auto Kolam Size`).
- **Live Bottom Camera Feed & VIO (`kolam_bot/vision/camera_ai.py`):** Tracks floor texture optical flow (`px`), estimates VIO drift (`cm`), and monitors floor edge safety (`Edge: OK`).
- **Hybrid Pure-Pursuit + Residual PPO (`models/kolam_residual_ppo.zip`):** Toggle live between deterministic Pure-Pursuit and the trained Stable-Baselines3 PPO residual policy (`P` key).
- **One-Click Desktop Launcher (`Kolam.bat` / `Kolam.pyw`):** Dark-themed GUI launcher to start the Bot Simulator, Step-by-Step Guide, or both without terminal commands.

---

## Visual Walkthrough

### 1. Interactive Step-by-Step Kolam Guide (`kolam_guide.ui.app`)
Decomposes patterns into numbered *pulli* dots (`1,1`–`3,3`) and ordered drawing steps with voice narration:
<p align="center">
  <img src="assets/guide_main.png" alt="Kolam Step-by-Step Guide" width="760" />
</p>

### 2. Autonomous Terrain Discovery & Bottom Camera VIO (`kolam_bot.ui.app`)
Maps the safe drawing area (`EXPLORE_SURFACE`) while streaming live optical-flow vectors from the downward camera:
<p align="center">
  <img src="assets/bot_explore.png" alt="Terrain Discovery and Bottom Camera Feed" width="760" />
</p>

### 3. Autonomous Drawing with Residual PPO (`kolam_bot.ui.app`)
Executes `STAMP_DOTS` and `DRAW_STROKE` under `RL Policy (PPO)`, showing stamped rice-flour dots in both the floor canvas and bottom camera feed:
<p align="center">
  <img src="assets/bot_active_draw.png" alt="Residual PPO Drawing 1-3-5-3-1 Sikku" width="760" />
</p>

---

## Project Folder Structure

```text
Kolam/
│
├── .gitignore
├── LICENSE                          # MIT License
├── README.md
├── requirements.txt
├── Kolam.bat                        # Double-clickable Windows launcher
├── Kolam.pyw                        # GUI app launcher (Bot, Guide, or Both)
├── Kolam_Presentation.pptx          # 8-slide project presentation deck with live screenshots
│
├── assets/
│   ├── guide_main.png               # Step-by-Step Guide screenshot
│   ├── bot_explore.png              # Terrain discovery & Bottom Camera VIO screenshot
│   └── bot_active_draw.png          # Residual PPO drawing screenshot
│
├── kolam_bot/                       # Autonomous Kolam-drawing robot simulator
│   ├── config.py                    # BotConfig and FloorConfig dataclasses
│   ├── controller/                  # MissionController state machine
│   ├── planner/                     # Kolam analysis -> BotMissionPlan compiler
│   ├── rl/
│   │   ├── env.py                   # KolamDrawEnv (14-D obs, 2-D residual action)
│   │   └── train.py                 # Stable-Baselines3 PPO training script
│   ├── sim/                         # FloorWorld, terrain presets, KolamBotSim physics
│   ├── ui/app.py                    # Pygame split-screen simulator UI
│   └── vision/camera_ai.py          # BottomCameraProcessor (optical flow & VIO)
│
├── kolam_guide/                     # Kolam vision analysis & step-by-step guide
│   ├── narrator/                    # Ordered drawing step builder
│   ├── ui/app.py                    # Tkinter desktop guide UI
│   ├── vision/                      # Analyzer, graph tracer, primitives, sample dataset
│   └── voice/speaker.py             # pyttsx3 offline voice coach
│
├── models/
│   └── kolam_residual_ppo.zip       # Pretrained Residual PPO policy checkpoint
│
└── tests/                           # Unit tests (pytest)
```

---

## Quick Start

### Option A: Double-Click Desktop Launcher (Windows)
After setting up the virtual environment below, simply double-click **`Kolam.bat`** in File Explorer to open the **Kolam Launcher** UI.

### Option B: Command-Line Setup

```powershell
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

### Run the Applications

1. **Kolam-Drawing Bot Simulator (Pygame):**
   ```bash
   python -m kolam_bot.ui.app
   ```
2. **Step-by-Step Kolam Guide (Tkinter):**
   ```bash
   python -m kolam_guide.ui.app
   ```
3. **Train the Residual PPO Policy:**
   ```bash
   python -m kolam_bot.rl.train --timesteps 40000 --save-path models/kolam_residual_ppo.zip
   ```
4. **Run the Unit Test Suite:**
   ```bash
   python -m pytest
   ```

### Simulator Keyboard Controls

| Key | Action |
|---|---|
| `SPACE` | Pause / Resume simulation |
| `P` | Toggle between **Base Pure-Pursuit** and **RL Policy (PPO)** |
| `T` | Switch terrain size preset |
| `1` / `2` / `3` | Switch built-in sample Kolam (`3x3 Kambi Star`, `1-3-5-3-1 Sikku`, `4x4 Lotus`) |
| `O` | Open a custom Kolam photo |
| `F` | Cycle simulation speed (`1x`–`8x`) |
| `B` | Toggle Blueprint Guide overlay |
| `R` | Reset current mission |

### Optional: Gemini Vision Support
Set `GEMINI_API_KEY` in your environment (or via the **AI Vision Key...** button inside `kolam_guide.ui.app`) to enable optional cloud-assisted vision interpretation. Offline CV works without any API key.

---

## Conclusion

Kolam demonstrates how traditional geometric art can be preserved and automated through a unified computer-vision and robotics pipeline. By pairing adaptive skeleton-graph decomposition with a step-by-step voice-guided teacher and a simulated differential-drive robot equipped with optical-flow VIO and Residual PPO control, the project serves both as an accessible learning tool and a sim-to-real robotics testbed.

---

## Limitations & Responsible Use

- **Simulation Environment:** Robot physics, flour dispensing, and bottom-camera optical flow are simulated in 2D (`KolamBotSim` / `FloorWorld`); physical hardware deployment requires camera calibration and motor controller tuning.
- **Image Quality Sensitivity:** Custom Kolam photos with heavy shadows, perspective skew, or low contrast may require polarity inversion or clean cropping for optimal *pulli* and stroke extraction.

---

## License

This project is licensed under the [MIT License](LICENSE).

## Author

- **Name:** Thillai Valavan
- **GitHub:** [HoraceHoney](https://github.com/HoraceHoney)
- **Project:** Kolam (Computer Vision & Autonomous Robotics)
