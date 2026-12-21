"""Differential-drive Kolam robot kinematics and bottom-camera renderer."""

from __future__ import annotations

import math

import cv2
import numpy as np

from kolam_bot.config import BotConfig
from kolam_bot.sim.floor import FloorWorld


class KolamBotSim:
    """Simulates differential-drive motion, actuators, and downward camera."""

    def __init__(self, cfg: BotConfig | None = None, x_m: float = 0.25, y_m: float = 0.25, theta: float = 0.0) -> None:
        self.cfg = cfg or BotConfig()
        self.x_m = x_m
        self.y_m = y_m
        self.theta = theta
        self.v = 0.0
        self.omega = 0.0

        self.brush_on = False
        self.wipe_on = False
        self.nozzle_on = False
        self.stamp_pending = False
        self.flour_g = self.cfg.flour_capacity_g

        self._prev_nozzle_pos: tuple[float, float] | None = None
        self._rng = np.random.default_rng(7)
        self._vignette = self._build_vignette(self.cfg.camera_res_px)

    @staticmethod
    def _build_vignette(size: int) -> np.ndarray:
        yy, xx = np.mgrid[0:size, 0:size]
        cx = (size - 1) / 2.0
        r2 = ((xx - cx) ** 2 + (yy - cx) ** 2) / (cx * cx + 1e-6)
        vig = np.clip(1.0 - 0.28 * r2, 0.55, 1.0).astype(np.float32)
        return vig[..., None]

    def _offset_world(self, dx_local: float) -> tuple[float, float]:
        return (
            self.x_m + dx_local * math.cos(self.theta),
            self.y_m + dx_local * math.sin(self.theta),
        )

    @property
    def camera_pos(self) -> tuple[float, float]:
        return self._offset_world(self.cfg.camera_offset_x_m)

    @property
    def brush_pos(self) -> tuple[float, float]:
        return self._offset_world(self.cfg.brush_offset_x_m)

    @property
    def nozzle_pos(self) -> tuple[float, float]:
        return self._offset_world(self.cfg.nozzle_offset_x_m)

    def step(
        self,
        dt: float,
        v_cmd: float,
        omega_cmd: float,
        floor: FloorWorld,
        flow_rate_gps: float = 1.6,
    ) -> None:
        """Advance kinematics and apply brush/wipe/nozzle interactions on the floor."""
        self.v = float(np.clip(v_cmd, -self.cfg.max_linear_speed, self.cfg.max_linear_speed))
        self.omega = float(np.clip(omega_cmd, -self.cfg.max_angular_speed, self.cfg.max_angular_speed))

        # Slight realistic wheel slip / encoder noise
        v_actual = self.v * (1.0 + float(self._rng.normal(0.0, 0.004)))
        w_actual = self.omega + float(self._rng.normal(0.0, 0.002))

        self.theta = (self.theta + w_actual * dt + math.pi) % (2.0 * math.pi) - math.pi
        self.x_m = float(np.clip(self.x_m + v_actual * math.cos(self.theta) * dt, 0.14, floor.cfg.width_m - 0.14))
        self.y_m = float(np.clip(self.y_m + v_actual * math.sin(self.theta) * dt, 0.14, floor.cfg.height_m - 0.14))

        if self.brush_on:
            bx, by = self.brush_pos
            floor.sweep_at(bx, by, radius_m=self.cfg.radius_m * 0.95)
        if self.wipe_on:
            wx, wy = self.brush_pos
            floor.wipe_at(wx, wy, radius_m=self.cfg.radius_m * 0.85)

        nx, ny = self.nozzle_pos
        if self.stamp_pending and self.flour_g > 0.0:
            floor.deposit_flour_dot(nx, ny, radius_m=0.015)
            self.flour_g = max(0.0, self.flour_g - 0.25)
            self.stamp_pending = False

        if self.nozzle_on and self.flour_g > 0.0:
            if self._prev_nozzle_pos is not None:
                floor.deposit_flour_segment(self._prev_nozzle_pos, (nx, ny))
            else:
                floor.deposit_flour_dot(nx, ny, radius_m=0.006)
            self.flour_g = max(0.0, self.flour_g - flow_rate_gps * dt)
            self._prev_nozzle_pos = (nx, ny)
        else:
            self._prev_nozzle_pos = None

        floor.step_environment(dt)

    def render_bottom_camera(self, floor: FloorWorld, world_bgr: np.ndarray | None = None) -> np.ndarray:
        """Render the rotated downward-facing chassis camera frame (160x160 BGR)."""
        if world_bgr is None:
            world_bgr = floor.render_world_bgr()

        cam_x, cam_y = self.camera_pos
        cx_px = cam_x * floor.cfg.pixels_per_meter
        cy_px = cam_y * floor.cfg.pixels_per_meter

        fov_px = self.cfg.camera_fov_m * floor.cfg.pixels_per_meter
        res = self.cfg.camera_res_px
        scale = res / fov_px

        # Rotate floor so robot's forward (+x) points UP in camera frame
        angle_deg = math.degrees(self.theta) + 90.0
        M = cv2.getRotationMatrix2D((cx_px, cy_px), angle_deg, scale)
        M[0, 2] += res / 2.0 - cx_px
        M[1, 2] += res / 2.0 - cy_px

        patch = cv2.warpAffine(
            world_bgr,
            M,
            (res, res),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(30, 30, 32),
        )
        lit = (patch.astype(np.float32) * self._vignette).clip(0, 255).astype(np.uint8)
        return lit
