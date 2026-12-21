"""Physical configuration dataclasses for the Kolam bot and floor world."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class BotConfig:
    """Physical dimensions and actuator limits for the differential-drive bot."""

    wheel_base_m: float = 0.22
    radius_m: float = 0.14
    camera_offset_x_m: float = 0.06   # Front-bottom camera inspects floor ahead
    brush_offset_x_m: float = 0.0     # Center sweep brush
    nozzle_offset_x_m: float = 0.0    # Center-mounted nozzle (zero swing on turns)
    max_linear_speed: float = 0.36    # m/s
    max_angular_speed: float = 2.6    # rad/s
    flour_capacity_g: float = 250.0
    camera_fov_m: float = 0.24        # Width/height of bottom camera footprint on floor
    camera_res_px: int = 160


@dataclass(slots=True)
class FloorConfig:
    """Metric and pixel dimensions of the threshold floor simulation."""

    width_m: float = 1.8
    height_m: float = 1.8
    pixels_per_meter: int = 400       # 720 x 720 canvas

    @property
    def width_px(self) -> int:
        return int(round(self.width_m * self.pixels_per_meter))

    @property
    def height_px(self) -> int:
        return int(round(self.height_m * self.pixels_per_meter))
