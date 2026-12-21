"""Autonomous state machine: EXPLORE_SURFACE -> DRAW_TRAVEL -> DRAW_STROKE -> DONE."""

from __future__ import annotations

from enum import Enum
import math
from typing import Callable

from kolam_bot.planner import BotMissionPlan
from kolam_bot.sim import KolamBotSim
from kolam_bot.vision import CameraTelemetry


class MissionState(str, Enum):
    EXPLORE_SURFACE = "EXPLORE_SURFACE"
    STAMP_DOTS = "STAMP_DOTS"
    DRAW_TRAVEL = "DRAW_TRAVEL"
    DRAW_STROKE = "DRAW_STROKE"
    DONE = "DONE"


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class MissionController:
    """Discovers unknown terrain from top-right via bottom camera, then draws Kolam."""

    _PROBE_HEADINGS = (math.pi, math.pi / 2.0, 0.0, -math.pi / 2.0)  # W, S, E, N

    def __init__(
        self,
        plan: BotMissionPlan | None = None,
        on_terrain_mapped: Callable[
            [tuple[float, float, float, float], tuple[float, float], float], BotMissionPlan
        ]
        | None = None,
    ) -> None:
        self.plan = plan
        self.on_terrain_mapped = on_terrain_mapped
        if plan is None:
            self.state = MissionState.EXPLORE_SURFACE
        elif plan.dots_m:
            self.state = MissionState.STAMP_DOTS
        elif plan.strokes:
            self.state = MissionState.DRAW_TRAVEL
        else:
            self.state = MissionState.DONE

        # Exploration state
        self._explore_phase = 0  # 0:West, 1:South, 2:East, 3:North
        self._backing_ticks = 0
        self._bounds: dict[str, float] = {}
        self.explore_trace: list[tuple[float, float]] = []
        self.discovered_bounds_m: tuple[float, float, float, float] | None = None
        self.safe_kolam_size_m: float | None = None

        # Visual-inertial odometry (estimated pose driven by bottom camera + wheels)
        self.est_x_m: float | None = None
        self.est_y_m: float | None = None
        self.est_theta: float | None = None

        # Dot-stamping & Drawing state
        self.dot_idx = 0
        self.stroke_idx = 0
        self.point_idx = 0
        self._prev_err_theta = 0.0

    def pose_drift_m(self, bot: KolamBotSim) -> float:
        """Return Euclidean error (meters) between estimated VIO pose and ground truth."""
        if self.est_x_m is None or self.est_y_m is None:
            return 0.0
        return math.hypot(bot.x_m - self.est_x_m, bot.y_m - self.est_y_m)

    def update_odometry(
        self, dt: float, bot: KolamBotSim, telemetry: CameraTelemetry | None
    ) -> None:
        """Fuse bottom-camera optical flow with wheel motion to update (est_x, est_y, est_theta)."""
        if self.est_x_m is None or self.est_y_m is None or self.est_theta is None:
            self.est_x_m = bot.x_m
            self.est_y_m = bot.y_m
            self.est_theta = bot.theta
            return

        # Gyro / wheel angular update
        self.est_theta = _wrap_angle(self.est_theta + bot.omega * dt)
        wheel_fwd = bot.v * dt

        d_lat = 0.0
        if abs(bot.v) < 0.01:
            d_fwd = 0.0
        elif telemetry is not None and (abs(telemetry.flow_dx_px) > 0.05 or abs(telemetry.flow_dy_px) > 0.05):
            m_per_px = bot.cfg.camera_fov_m / bot.cfg.camera_res_px
            cam_fwd = telemetry.flow_dy_px * m_per_px
            # Subtract lateral optical flow induced by camera lever-arm during rotation
            cam_lat = -telemetry.flow_dx_px * m_per_px - bot.omega * bot.cfg.camera_offset_x_m * dt
            # Complementary fusion: trust camera when moving, reject wild flow outliers
            if abs(cam_fwd - wheel_fwd) < 0.03:
                d_fwd = 0.55 * cam_fwd + 0.45 * wheel_fwd
            else:
                d_fwd = wheel_fwd
            d_lat = 0.0
        else:
            d_fwd = wheel_fwd
            d_lat = 0.0

        c = math.cos(self.est_theta)
        s = math.sin(self.est_theta)
        self.est_x_m += d_fwd * c - d_lat * s
        self.est_y_m += d_fwd * s + d_lat * c

    @property
    def draw_progress_percent(self) -> float:
        if self.state == MissionState.EXPLORE_SURFACE or self.plan is None:
            return 0.0
        if self.state == MissionState.DONE:
            return 100.0
        total_dots = len(self.plan.dots_m)
        total_pts = sum(len(s.points) for s in self.plan.strokes)
        total_units = max(1, total_dots + total_pts)
        if self.state == MissionState.STAMP_DOTS:
            done_units = self.dot_idx
        else:
            done_units = total_dots + sum(len(s.points) for s in self.plan.strokes[: self.stroke_idx]) + self.point_idx
        return min(100.0, 100.0 * done_units / total_units)

    def _drive_toward(
        self,
        curr_x: float,
        curr_y: float,
        curr_theta: float,
        target_x: float,
        target_y: float,
        max_speed: float,
    ) -> tuple[float, float, float]:
        """PD heading + curvature-damped speed controller returning (v, omega, distance)."""
        dx = target_x - curr_x
        dy = target_y - curr_y
        dist = math.hypot(dx, dy)
        desired_theta = math.atan2(dy, dx)
        err_theta = _wrap_angle(desired_theta - curr_theta)
        d_err = _wrap_angle(err_theta - self._prev_err_theta)
        self._prev_err_theta = err_theta

        omega = 5.2 * err_theta + 0.6 * d_err
        if abs(err_theta) > 0.70:  # Rotate cleanly in place on sharp corners (>40 deg)
            v = 0.0
        else:
            v = max_speed * max(0.20, math.cos(err_theta) ** 2)
            if dist < 0.035:
                v = min(v, max(0.06, dist * 2.8))
        return v, omega, dist

    def _step_explore(
        self, bot: KolamBotSim, telemetry: CameraTelemetry | None
    ) -> tuple[float, float, float]:
        bot.brush_on = False
        bot.wipe_on = False
        bot.nozzle_on = False

        if not self.explore_trace or math.hypot(
            bot.x_m - self.explore_trace[-1][0], bot.y_m - self.explore_trace[-1][1]
        ) > 0.03:
            self.explore_trace.append((bot.x_m, bot.y_m))

        # Back up slightly after hitting a boundary before turning to next leg
        if self._backing_ticks > 0:
            self._backing_ticks -= 1
            return -0.22, 0.0, 0.0

        target_theta = self._PROBE_HEADINGS[self._explore_phase]
        curr_th = self.est_theta if self.est_theta is not None else bot.theta
        curr_x = self.est_x_m if self.est_x_m is not None else bot.x_m
        curr_y = self.est_y_m if self.est_y_m is not None else bot.y_m
        err = _wrap_angle(target_theta - curr_th)
        if abs(err) > 0.08:
            return 0.0, 4.5 * err, 0.0

        if telemetry is not None and telemetry.edge_ahead:
            cam_x = curr_x + bot.cfg.camera_offset_x_m * math.cos(curr_th)
            cam_y = curr_y + bot.cfg.camera_offset_x_m * math.sin(curr_th)
            fov_ahead = bot.cfg.camera_fov_m * 0.36
            if self._explore_phase == 0:
                self._bounds["min_x"] = cam_x - fov_ahead
            elif self._explore_phase == 1:
                self._bounds["max_y"] = cam_y + fov_ahead
            elif self._explore_phase == 2:
                self._bounds["max_x"] = cam_x + fov_ahead
            elif self._explore_phase == 3:
                self._bounds["min_y"] = cam_y - fov_ahead

            self._explore_phase += 1
            self._backing_ticks = 14

            if self._explore_phase >= 4:
                min_x = self._bounds["min_x"]
                min_y = self._bounds["min_y"]
                max_x = self._bounds["max_x"]
                max_y = self._bounds["max_y"]
                self.discovered_bounds_m = (min_x, min_y, max_x, max_y)

                w_m = max(0.35, max_x - min_x)
                h_m = max(0.35, max_y - min_y)
                margin = 0.14
                safe_size = max(0.25, min(w_m, h_m) - 2.0 * margin)
                safe_center = ((min_x + max_x) / 2.0, (min_y + max_y) / 2.0)
                self.safe_kolam_size_m = safe_size

                if self.on_terrain_mapped is not None:
                    self.plan = self.on_terrain_mapped(
                        self.discovered_bounds_m, safe_center, safe_size
                    )
                if self.plan and self.plan.dots_m:
                    self.state = MissionState.STAMP_DOTS
                elif self.plan and self.plan.strokes:
                    self.state = MissionState.DRAW_TRAVEL
                else:
                    self.state = MissionState.DONE
                return 0.0, 0.0, 0.0

            return -0.18, 0.0, 0.0

        return 0.30, 3.0 * err, 0.0

    def compute_control(
        self,
        bot: KolamBotSim,
        telemetry: CameraTelemetry | None = None,
        dt: float = 1.0 / 60.0,
    ) -> tuple[float, float, float]:
        """Return (v_cmd, omega_cmd, flow_rate_gps) using estimated VIO pose."""
        self.update_odometry(dt, bot, telemetry)
        est_x = self.est_x_m if self.est_x_m is not None else bot.x_m
        est_y = self.est_y_m if self.est_y_m is not None else bot.y_m
        est_th = self.est_theta if self.est_theta is not None else bot.theta
        est_nx = est_x + bot.cfg.nozzle_offset_x_m * math.cos(est_th)
        est_ny = est_y + bot.cfg.nozzle_offset_x_m * math.sin(est_th)

        if self.state == MissionState.DONE:
            bot.brush_on = False
            bot.wipe_on = False
            bot.nozzle_on = False
            return 0.0, 0.0, 0.0

        if self.state == MissionState.EXPLORE_SURFACE:
            return self._step_explore(bot, telemetry)

        if telemetry is not None and not telemetry.is_dry_enough:
            bot.brush_on = False
            bot.nozzle_on = False
            return 0.0, 0.0, 0.0

        if self.state == MissionState.STAMP_DOTS:
            bot.brush_on = False
            bot.nozzle_on = False
            if self.plan is None or self.dot_idx >= len(self.plan.dots_m):
                self.state = (
                    MissionState.DRAW_TRAVEL
                    if (self.plan and self.plan.strokes)
                    else MissionState.DONE
                )
                return 0.0, 0.0, 0.0

            dx_t, dy_t = self.plan.dots_m[self.dot_idx]
            v, omega, _ = self._drive_toward(est_nx, est_ny, est_th, dx_t, dy_t, max_speed=0.34)
            if math.hypot(dx_t - est_nx, dy_t - est_ny) < 0.018:
                bot.stamp_pending = True
                self.dot_idx += 1
                return 0.0, 0.0, 0.0
            return v, omega, 0.0

        if self.plan is None or self.stroke_idx >= len(self.plan.strokes):
            self.state = MissionState.DONE
            bot.nozzle_on = False
            return 0.0, 0.0, 0.0

        stroke = self.plan.strokes[self.stroke_idx]

        if self.state == MissionState.DRAW_TRAVEL:
            bot.brush_on = False
            bot.nozzle_on = False
            target = stroke.points[0]
            v, omega, _ = self._drive_toward(est_x, est_y, est_th, target.x_m, target.y_m, max_speed=0.32)
            dist_nozzle = math.hypot(target.x_m - est_nx, target.y_m - est_ny)
            if dist_nozzle < 0.024:
                # Pre-align heading only for straight LINEs (sharp perpendicular corners)
                if stroke.primitive_type == "LINE" and len(stroke.points) >= 2:
                    p0, p1 = stroke.points[0], stroke.points[-1]
                    start_th = math.atan2(p1.y_m - p0.y_m, p1.x_m - p0.x_m)
                    align_err = _wrap_angle(start_th - est_th)
                    if abs(align_err) > 0.22:
                        return 0.0, 4.8 * align_err, 0.0
                self.state = MissionState.DRAW_STROKE
                self.point_idx = 1 if len(stroke.points) > 1 else 0
                return 0.0, 0.0, 0.0
            return v, omega, 0.0

        if self.state == MissionState.DRAW_STROKE:
            bot.brush_on = False
            bot.nozzle_on = True
            if self.point_idx >= len(stroke.points):
                self.stroke_idx += 1
                self.point_idx = 0
                self.state = MissionState.DRAW_TRAVEL if self.stroke_idx < len(self.plan.strokes) else MissionState.DONE
                bot.nozzle_on = False
                return 0.0, 0.0, 0.0

            target = stroke.points[self.point_idx]
            if stroke.primitive_type == "LINE" and len(stroke.points) >= 2:
                # Heading-locked straight-line controller with cross-track correction
                p_s, p_e = stroke.points[0], stroke.points[-1]
                ldx, ldy = p_e.x_m - p_s.x_m, p_e.y_m - p_s.y_m
                llen = math.hypot(ldx, ldy) or 1.0
                line_th = math.atan2(ldy, ldx)
                # Signed cross-track error (positive = left of line)
                cte = ((est_nx - p_s.x_m) * (-ldy) + (est_ny - p_s.y_m) * ldx) / llen
                desired_th = _wrap_angle(line_th - max(-0.45, min(0.45, 2.4 * cte)))
                err_th = _wrap_angle(desired_th - est_th)
                omega = 5.0 * err_th
                v = 0.0 if abs(err_th) > 0.65 else target.target_speed * max(0.25, math.cos(err_th) ** 2)
            else:
                # Curvature-feedforward controller for ARC and CURVE primitives
                look_idx = min(len(stroke.points) - 1, self.point_idx + 1)
                look_pt = stroke.points[look_idx]
                v, omega_fb, _ = self._drive_toward(
                    est_nx, est_ny, est_th, look_pt.x_m, look_pt.y_m, max_speed=target.target_speed
                )
                omega = omega_fb + v * target.curvature

            dist_nozzle = math.hypot(target.x_m - est_nx, target.y_m - est_ny)
            is_last = self.point_idx == len(stroke.points) - 1
            passed_end = False
            if is_last and len(stroke.points) >= 2 and dist_nozzle < 0.032:
                prev_pt = stroke.points[-2]
                tx_dir = target.x_m - prev_pt.x_m
                ty_dir = target.y_m - prev_pt.y_m
                passed_end = ((est_nx - target.x_m) * tx_dir + (est_ny - target.y_m) * ty_dir) >= 0.0
            tol = 0.014 if is_last else 0.024
            if dist_nozzle < tol or passed_end:
                self.point_idx += 1
            return v, omega, target.flow_rate_gps

        return 0.0, 0.0, 0.0
