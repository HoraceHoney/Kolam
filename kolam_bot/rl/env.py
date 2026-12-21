"""Gymnasium environment for Residual PPO Kolam-drawing control."""

from __future__ import annotations

import math
from typing import Any

import cv2
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from kolam_bot.config import BotConfig, FloorConfig
from kolam_bot.controller import MissionController, MissionState
from kolam_bot.planner import BotMissionPlan, compile_kolam_mission
from kolam_bot.sim import FloorWorld, KolamBotSim
from kolam_guide.vision import analyze_kolam_image
from kolam_guide.vision.dataset import KolamSample, load_kolam_dataset


def render_plan_target_mask(plan: BotMissionPlan, floor_cfg: FloorConfig) -> np.ndarray:
    """Rasterize BotMissionPlan strokes and Pulli dots onto a binary floor mask."""
    mask = np.zeros((floor_cfg.height_px, floor_cfg.width_px), dtype=np.uint8)
    t_px = max(2, int(round(0.014 * floor_cfg.pixels_per_meter)))
    dot_r = max(3, int(round(0.015 * floor_cfg.pixels_per_meter)))
    for dx_m, dy_m in plan.dots_m:
        cv2.circle(
            mask,
            (int(round(dx_m * floor_cfg.pixels_per_meter)), int(round(dy_m * floor_cfg.pixels_per_meter))),
            dot_r,
            255,
            -1,
        )
    for st in plan.strokes:
        if len(st.points) >= 2:
            pts = np.array(
                [
                    [int(round(p.x_m * floor_cfg.pixels_per_meter)), int(round(p.y_m * floor_cfg.pixels_per_meter))]
                    for p in st.points
                ],
                dtype=np.int32,
            ).reshape(-1, 1, 2)
            cv2.polylines(mask, [pts], False, 255, thickness=t_px, lineType=cv2.LINE_AA)
    return mask


def compute_picture_match_dice(
    flour_mask: np.ndarray,
    target_mask: np.ndarray,
) -> float:
    """Compute Dice/F1 similarity in [0, 1] between deposited rice flour and target Kolam."""
    pred = flour_mask > 0.25
    tgt = target_mask > 0
    if not np.any(pred) or not np.any(tgt):
        return 0.0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    pred_d = cv2.dilate(pred.astype(np.uint8), k) > 0
    tgt_d = cv2.dilate(tgt.astype(np.uint8), k) > 0
    tp_pred = float(np.sum(pred & tgt_d))
    tp_tgt = float(np.sum(tgt & pred_d))
    return (tp_pred + tp_tgt) / float(np.sum(pred) + np.sum(tgt))


def build_rl_observation(
    bot: KolamBotSim,
    ctrl: MissionController,
    edge_ahead: bool = False,
    on_drawable: bool = True,
    flour_ratio: float = 0.0,
) -> np.ndarray:
    """Build the 14-D robot-frame observation vector shared by RL training & UI inference."""
    plan = ctrl.plan
    if plan is None or not plan.strokes or ctrl.stroke_idx >= len(plan.strokes):
        return np.zeros(14, dtype=np.float32)

    stroke = plan.strokes[ctrl.stroke_idx]
    p_idx = min(ctrl.point_idx, len(stroke.points) - 1)
    p0 = stroke.points[p_idx]
    p1 = stroke.points[min(p_idx + 2, len(stroke.points) - 1)]
    p2 = stroke.points[min(p_idx + 4, len(stroke.points) - 1)]

    nx, ny = bot.nozzle_pos
    c_th = math.cos(bot.theta)
    s_th = math.sin(bot.theta)

    def to_local(wx: float, wy: float) -> tuple[float, float]:
        dx, dy = wx - nx, wy - ny
        return (c_th * dx + s_th * dy, -s_th * dx + c_th * dy)

    dx0, dy0 = to_local(p0.x_m, p0.y_m)
    dx1, dy1 = to_local(p1.x_m, p1.y_m)
    dx2, dy2 = to_local(p2.x_m, p2.y_m)

    desired_th = math.atan2(p0.y_m - bot.y_m, p0.x_m - bot.x_m)
    err_th = (desired_th - bot.theta + math.pi) % (2.0 * math.pi) - math.pi

    obs = np.array(
        [
            np.clip(dx0, -1.0, 1.0),
            np.clip(dy0, -1.0, 1.0),
            np.clip(dx1, -1.0, 1.0),
            np.clip(dy1, -1.0, 1.0),
            np.clip(dx2, -1.0, 1.0),
            np.clip(dy2, -1.0, 1.0),
            math.sin(err_th),
            math.cos(err_th),
            bot.v / max(bot.cfg.max_linear_speed, 1e-3),
            bot.omega / max(bot.cfg.max_angular_speed, 1e-3),
            1.0 if bot.nozzle_on else 0.0,
            1.0 if edge_ahead else 0.0,
            1.0 if on_drawable else 0.0,
            float(np.clip(flour_ratio * 10.0, 0.0, 1.0)),
        ],
        dtype=np.float32,
    )
    return obs


class KolamDrawEnv(gym.Env):
    """Gymnasium environment for training Residual PPO on Kolam drawing."""

    metadata = {"render_modes": []}

    def __init__(self, max_steps: int = 1800) -> None:
        super().__init__()
        self.max_steps = max_steps
        self.floor_cfg = FloorConfig(pixels_per_meter=200)
        self.bot_cfg = BotConfig()

        # Pre-compile dataset plans once so episode resets are instant
        self._samples: list[KolamSample] = load_kolam_dataset()
        self._compiled: list[tuple[BotMissionPlan, np.ndarray]] = []
        for s in self._samples:
            analysis = analyze_kolam_image(s.image_bgr)
            plan = compile_kolam_mission(analysis, self.floor_cfg, target_size_m=0.85)
            if plan.strokes:
                t_mask = render_plan_target_mask(plan, self.floor_cfg)
                self._compiled.append((plan, t_mask))

        self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(14,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        self.floor: FloorWorld | None = None
        self.bot: KolamBotSim | None = None
        self.ctrl: MissionController | None = None
        self.target_mask: np.ndarray | None = None
        self.target_dilated: np.ndarray | None = None
        self._prev_on_target = 0.0
        self._prev_off_target = 0.0
        self._step_count = 0

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        idx = int(self.np_random.integers(0, len(self._compiled)))
        plan, t_mask = self._compiled[idx]
        self.target_mask = t_mask
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.target_dilated = cv2.dilate(t_mask, k) > 0

        self.floor = FloorWorld(self.floor_cfg, seed=int(self.np_random.integers(0, 10000)))
        start_pt = plan.strokes[0].points[0]
        jx = float(self.np_random.normal(0.0, 0.02))
        jy = float(self.np_random.normal(0.0, 0.02))
        jth = float(self.np_random.uniform(-math.pi, math.pi))
        self.bot = KolamBotSim(self.bot_cfg, x_m=start_pt.x_m + jx, y_m=start_pt.y_m + jy, theta=jth)
        self.ctrl = MissionController(plan=plan)
        self.ctrl.state = MissionState.DRAW_TRAVEL if plan.strokes else MissionState.DONE
        self._prev_on_target = 0.0
        self._prev_off_target = 0.0
        self._step_count = 0

        obs = build_rl_observation(self.bot, self.ctrl)
        return obs, {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        assert self.bot is not None and self.ctrl is not None and self.floor is not None
        assert self.target_mask is not None and self.target_dilated is not None

        self._step_count += 1
        prev_stroke = self.ctrl.stroke_idx
        prev_pt = self.ctrl.point_idx

        base_v, base_w, flow_gps = self.ctrl.compute_control(self.bot, None)
        dv = float(np.clip(action[0], -1.0, 1.0)) * 0.08
        dw = float(np.clip(action[1], -1.0, 1.0)) * 0.90
        self.bot.step(1.0 / 30.0, base_v + dv, base_w + dw, self.floor, flow_rate_gps=flow_gps)

        # Reward: on-target flour vs off-target flour + waypoint progress
        drawn = self.floor.flour_mask > 0.25
        on_target = float(np.sum(drawn & self.target_dilated))
        off_target = float(np.sum(drawn & (~self.target_dilated)))
        d_on = max(0.0, on_target - self._prev_on_target)
        d_off = max(0.0, off_target - self._prev_off_target)
        self._prev_on_target = on_target
        self._prev_off_target = off_target

        reward = 0.05 * d_on - 0.04 * d_off
        if self.ctrl.stroke_idx > prev_stroke or self.ctrl.point_idx > prev_pt:
            reward += 0.35

        # Cross-track penalty
        if self.ctrl.plan and self.ctrl.stroke_idx < len(self.ctrl.plan.strokes):
            st = self.ctrl.plan.strokes[self.ctrl.stroke_idx]
            pt = st.points[min(self.ctrl.point_idx, len(st.points) - 1)]
            nx, ny = self.bot.nozzle_pos
            err = math.hypot(pt.x_m - nx, pt.y_m - ny)
            reward -= 0.15 * err

        terminated = self.ctrl.state == MissionState.DONE
        truncated = self._step_count >= self.max_steps
        info: dict[str, Any] = {}
        if terminated or truncated:
            dice = compute_picture_match_dice(self.floor.flour_mask, self.target_mask)
            reward += 10.0 * dice
            info["picture_match_dice"] = dice

        obs = build_rl_observation(self.bot, self.ctrl)
        return obs, float(reward), terminated, truncated, info
