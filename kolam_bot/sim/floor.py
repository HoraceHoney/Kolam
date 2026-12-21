"""2D threshold floor model with dust, moisture, and rice-flour layers."""

from __future__ import annotations

import cv2
import numpy as np

from kolam_bot.config import FloorConfig


TERRAIN_PRESETS: dict[str, tuple[float, float, float, float]] = {
    "Porch Slab (1.25 x 1.15m)": (0.28, 0.32, 1.53, 1.47),
    "Narrow Doorstep (0.85 x 1.30m)": (0.48, 0.25, 1.33, 1.55),
    "Compact Mat (0.95 x 0.90m)": (0.42, 0.45, 1.37, 1.35),
}


class FloorWorld:
    """Simulates the threshold floor canvas with bounded drawable terrain and rice flour."""

    def __init__(
        self,
        cfg: FloorConfig | None = None,
        seed: int = 42,
        terrain_name: str = "Porch Slab (1.25 x 1.15m)",
    ) -> None:
        self.cfg = cfg or FloorConfig()
        self.rng = np.random.default_rng(seed)
        h, w = self.cfg.height_px, self.cfg.width_px

        self.terrain_name = terrain_name
        self.terrain_bounds_m = TERRAIN_PRESETS.get(terrain_name, (0.28, 0.32, 1.53, 1.47))

        # Off-slab surround is dark (~22 gray), drawable slab is textured slate (~70 gray)
        grain = self.rng.normal(0, 7.0, size=(h, w)).astype(np.float32)
        base = np.zeros((h, w, 3), dtype=np.float32)
        base[:, :, 0] = np.clip(22.0 + grain * 0.4, 12, 34)
        base[:, :, 1] = np.clip(22.0 + grain * 0.4, 12, 34)
        base[:, :, 2] = np.clip(26.0 + grain * 0.4, 14, 38)

        self.drawable_mask = np.zeros((h, w), dtype=bool)
        x0, y0 = self.m_to_px(self.terrain_bounds_m[0], self.terrain_bounds_m[1])
        x1, y1 = self.m_to_px(self.terrain_bounds_m[2], self.terrain_bounds_m[3])
        x0, x1 = max(0, x0), min(w, x1)
        y0, y1 = max(0, y0), min(h, y1)
        self.drawable_mask[y0:y1, x0:x1] = True

        slab_grain = self.rng.normal(0, 8.0, size=(y1 - y0, x1 - x0)).astype(np.float32)
        base[y0:y1, x0:x1, 0] = np.clip(76.0 + slab_grain, 48, 112)
        base[y0:y1, x0:x1, 1] = np.clip(72.0 + slab_grain, 46, 108)
        base[y0:y1, x0:x1, 2] = np.clip(70.0 + slab_grain, 44, 106)
        self.base_bgr = base.astype(np.uint8)
        cv2.rectangle(self.base_bgr, (x0, y0), (x1 - 1, y1 - 1), (105, 100, 96), 2)

        self.dust_mask = np.zeros((h, w), dtype=np.float32)
        self.moisture_mask = np.zeros((h, w), dtype=np.float32)
        self.flour_mask = np.zeros((h, w), dtype=np.float32)
        self.initial_dust_sum: float = 0.0

    def top_right_spawn(self) -> tuple[float, float]:
        """Return a safe (x_m, y_m) pose inside the top-right corner of the terrain."""
        _x0, y0, x1, _y1 = self.terrain_bounds_m
        return (x1 - 0.14, y0 + 0.14)

    def m_to_px(self, x_m: float, y_m: float) -> tuple[int, int]:
        px = int(round(x_m * self.cfg.pixels_per_meter))
        py = int(round(y_m * self.cfg.pixels_per_meter))
        return px, py

    def seed_dust(self, num_patches: int = 28) -> None:
        """Scatter realistic dust patches and specks across the threshold."""
        self.dust_mask.fill(0.0)
        h, w = self.dust_mask.shape
        margin = int(0.18 * self.cfg.pixels_per_meter)
        for _ in range(num_patches):
            cx = int(self.rng.integers(margin, max(margin + 1, w - margin)))
            cy = int(self.rng.integers(margin, max(margin + 1, h - margin)))
            rx = int(self.rng.integers(10, 32))
            ry = int(self.rng.integers(8, 26))
            angle = float(self.rng.uniform(0, 180))
            intensity = float(self.rng.uniform(0.45, 0.95))
            cv2.ellipse(self.dust_mask, (cx, cy), (rx, ry), angle, 0, 360, intensity, -1)

        # Fine scattered specks
        for _ in range(180):
            cx = int(self.rng.integers(margin, max(margin + 1, w - margin)))
            cy = int(self.rng.integers(margin, max(margin + 1, h - margin)))
            r = int(self.rng.integers(2, 6))
            cv2.circle(self.dust_mask, (cx, cy), r, float(self.rng.uniform(0.6, 1.0)), -1)

        self.initial_dust_sum = float(np.sum(self.dust_mask))

    def clear_all_flour(self) -> None:
        self.flour_mask.fill(0.0)

    def sweep_at(self, x_m: float, y_m: float, radius_m: float = 0.13) -> None:
        cx, cy = self.m_to_px(x_m, y_m)
        r_px = max(2, int(round(radius_m * self.cfg.pixels_per_meter)))
        cv2.circle(self.dust_mask, (cx, cy), r_px, 0.0, -1)

    def wipe_at(self, x_m: float, y_m: float, radius_m: float = 0.11) -> None:
        cx, cy = self.m_to_px(x_m, y_m)
        r_px = max(2, int(round(radius_m * self.cfg.pixels_per_meter)))
        cv2.circle(self.dust_mask, (cx, cy), r_px, 0.0, -1)
        cv2.circle(self.moisture_mask, (cx, cy), r_px, 0.35, -1)

    def deposit_flour_dot(self, x_m: float, y_m: float, radius_m: float = 0.009) -> None:
        cx, cy = self.m_to_px(x_m, y_m)
        r_px = max(2, int(round(radius_m * self.cfg.pixels_per_meter)))
        cv2.circle(self.flour_mask, (cx, cy), r_px, 1.0, -1)

    def deposit_flour_segment(
        self, p0_m: tuple[float, float], p1_m: tuple[float, float], width_m: float = 0.011
    ) -> None:
        x0, y0 = self.m_to_px(p0_m[0], p0_m[1])
        x1, y1 = self.m_to_px(p1_m[0], p1_m[1])
        t_px = max(2, int(round(width_m * self.cfg.pixels_per_meter)))
        cv2.line(self.flour_mask, (x0, y0), (x1, y1), 1.0, thickness=t_px, lineType=cv2.LINE_AA)

    def step_environment(self, dt: float) -> None:
        """Evaporate floor moisture gradually over time."""
        if np.any(self.moisture_mask > 0):
            self.moisture_mask = np.maximum(0.0, self.moisture_mask - 0.12 * dt)

    def cleanliness_percent(self) -> float:
        if self.initial_dust_sum <= 1e-6:
            return 100.0
        rem = float(np.sum(self.dust_mask))
        return max(0.0, min(100.0, 100.0 * (1.0 - rem / self.initial_dust_sum)))

    def render_world_bgr(self) -> np.ndarray:
        """Composite base stone, dust, moisture sheen, and rice flour into BGR."""
        img = self.base_bgr.astype(np.float32)

        # Dust (warm tan-gray)
        d = self.dust_mask[..., None]
        dust_color = np.array([105.0, 118.0, 132.0], dtype=np.float32)
        img = img * (1.0 - 0.75 * d) + dust_color * (0.75 * d)

        # Moisture darkens stone slightly
        m = self.moisture_mask[..., None]
        img = img * (1.0 - 0.35 * m)

        # Crisp white rice flour
        f = self.flour_mask[..., None]
        flour_color = np.array([248.0, 248.0, 244.0], dtype=np.float32)
        img = img * (1.0 - f) + flour_color * f

        return np.clip(img, 0, 255).astype(np.uint8)
