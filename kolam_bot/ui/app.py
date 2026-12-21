"""Interactive Pygame split-screen simulator for the Kolam-drawing bot."""

from __future__ import annotations

import math
from pathlib import Path
import tkinter as tk
from tkinter import filedialog

import cv2
import numpy as np
import pygame

from kolam_bot.config import BotConfig, FloorConfig
from kolam_bot.controller import MissionController, MissionState
from kolam_bot.planner import BotMissionPlan, compile_kolam_mission
from kolam_bot.rl import build_rl_observation, compute_picture_match_dice, render_plan_target_mask
from kolam_bot.sim import FloorWorld, KolamBotSim
from kolam_bot.sim.floor import TERRAIN_PRESETS
from kolam_bot.vision import BottomCameraProcessor
from kolam_guide.vision import analyze_kolam_image
from kolam_guide.vision.samples import SAMPLE_GENERATORS


def _try_load_ppo_model(path: str = "models/kolam_residual_ppo.zip"):
    if not Path(path).exists():
        return None
    try:
        from stable_baselines3 import PPO

        return PPO.load(path)
    except Exception:
        return None


def _bgr_to_surface(bgr: np.ndarray) -> pygame.Surface:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))


def _pick_image_file() -> str | None:
    root = tk.Tk()
    root.withdraw()
    path = filedialog.askopenfilename(
        title="Select a Kolam Image for the Bot",
        filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.webp"), ("All files", "*.*")],
    )
    root.destroy()
    return path or None


def run_simulator(sample_name: str = "3x3 Kambi Star") -> None:
    pygame.init()
    win_w, win_h = 1100, 740
    screen = pygame.display.set_mode((win_w, win_h))
    pygame.display.set_caption("Kolam-Drawing Bot Simulator (Terrain Discovery + Bottom Camera)")
    clock = pygame.time.Clock()
    font_lg = pygame.font.SysFont("segoeui", 20, bold=True)
    font_md = pygame.font.SysFont("segoeui", 15)
    font_sm = pygame.font.SysFont("segoeui", 13)

    bot_cfg = BotConfig()
    floor_cfg = FloorConfig()
    sample_keys = list(SAMPLE_GENERATORS.keys())
    terrain_keys = list(TERRAIN_PRESETS.keys())
    terrain_idx = 0

    current_source: str | Path | np.ndarray = SAMPLE_GENERATORS[sample_name]()
    current_label = sample_name
    ppo_model = _try_load_ppo_model()
    use_rl = False  # Press P to toggle RL Policy vs Base Pure-Pursuit
    target_mask_ref: dict[str, np.ndarray | None] = {"mask": None}

    def init_mission(source: str | Path | np.ndarray, t_name: str):
        analysis = analyze_kolam_image(source)
        floor = FloorWorld(floor_cfg, terrain_name=t_name)
        sx, sy = floor.top_right_spawn()
        bot = KolamBotSim(bot_cfg, x_m=sx, y_m=sy, theta=math.pi)
        cam_ai = BottomCameraProcessor()
        target_mask_ref["mask"] = None

        def on_mapped(_bounds, center, size) -> BotMissionPlan:
            plan = compile_kolam_mission(analysis, floor_cfg, target_size_m=size, center_m=center)
            target_mask_ref["mask"] = render_plan_target_mask(plan, floor_cfg)
            return plan

        ctrl = MissionController(plan=None, on_terrain_mapped=on_mapped)
        return floor, bot, cam_ai, ctrl

    floor, bot, cam_ai, ctrl = init_mission(current_source, terrain_keys[terrain_idx])
    paused = False
    show_blueprint = True
    speed_mult = 2  # 1x, 2x, 4x, 8x

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    floor, bot, cam_ai, ctrl = init_mission(current_source, terrain_keys[terrain_idx])
                elif event.key == pygame.K_t:
                    terrain_idx = (terrain_idx + 1) % len(terrain_keys)
                    floor, bot, cam_ai, ctrl = init_mission(current_source, terrain_keys[terrain_idx])
                elif event.key == pygame.K_b:
                    show_blueprint = not show_blueprint
                elif event.key == pygame.K_p:
                    if ppo_model is None:
                        ppo_model = _try_load_ppo_model()
                    if ppo_model is not None:
                        use_rl = not use_rl
                elif event.key == pygame.K_f:
                    speed_mult = {1: 2, 2: 4, 4: 8, 8: 1}[speed_mult]
                elif event.key in (pygame.K_1, pygame.K_2, pygame.K_3):
                    idx = event.key - pygame.K_1
                    if idx < len(sample_keys):
                        current_label = sample_keys[idx]
                        current_source = SAMPLE_GENERATORS[current_label]()
                        floor, bot, cam_ai, ctrl = init_mission(current_source, terrain_keys[terrain_idx])
                elif event.key == pygame.K_o:
                    chosen = _pick_image_file()
                    if chosen:
                        current_label = Path(chosen).name
                        current_source = chosen
                        floor, bot, cam_ai, ctrl = init_mission(current_source, terrain_keys[terrain_idx])

        dt = 1.0 / 60.0
        world_bgr = floor.render_world_bgr()
        cam_frame = bot.render_bottom_camera(floor, world_bgr=world_bgr)
        telemetry = cam_ai.process_frame(cam_frame)

        if not paused:
            for _ in range(speed_mult):
                v_cmd, w_cmd, flow_gps = ctrl.compute_control(bot, telemetry, dt=dt)
                if use_rl and ppo_model is not None and ctrl.state in (MissionState.DRAW_TRAVEL, MissionState.DRAW_STROKE):
                    obs = build_rl_observation(
                        bot, ctrl, telemetry.edge_ahead, telemetry.on_drawable_surface, telemetry.flour_ratio
                    )
                    act, _ = ppo_model.predict(obs, deterministic=True)
                    v_cmd += float(act[0]) * 0.08
                    w_cmd += float(act[1]) * 0.90
                bot.step(dt, v_cmd, w_cmd, floor, flow_rate_gps=flow_gps)
                cam_frame = bot.render_bottom_camera(floor, world_bgr=world_bgr)
                telemetry = cam_ai.process_frame(cam_frame)
                if ctrl.state == MissionState.DONE:
                    break
            world_bgr = floor.render_world_bgr()

        screen.fill((24, 25, 32))

        # Left pane: 720x720 world
        world_surf = _bgr_to_surface(world_bgr)
        ox, oy = 10, 10
        screen.blit(world_surf, (ox, oy))

        # Exploration trace
        if len(ctrl.explore_trace) >= 2:
            trace_px = [
                (ox + int(px * floor_cfg.pixels_per_meter), oy + int(py * floor_cfg.pixels_per_meter))
                for px, py in ctrl.explore_trace
            ]
            pygame.draw.lines(screen, (0, 160, 190), False, trace_px, 1)

        # Discovered terrain box
        if ctrl.discovered_bounds_m is not None:
            bx0, by0, bx1, by1 = ctrl.discovered_bounds_m
            rx0, ry0 = floor.m_to_px(bx0, by0)
            rx1, ry1 = floor.m_to_px(bx1, by1)
            pygame.draw.rect(screen, (80, 220, 130), (ox + rx0, oy + ry0, rx1 - rx0, ry1 - ry0), 2)

        # Blueprint overlay (color-coded by LINE / ARC / CURVE primitive)
        if show_blueprint and ctrl.plan is not None:
            prim_colors = {
                "LINE": (80, 150, 225),
                "ARC": (80, 200, 140),
                "ELLIPSE": (255, 195, 80),
                "CURVE": (150, 125, 210),
            }
            for dx_m, dy_m in ctrl.plan.dots_m:
                dpx = ox + int(dx_m * floor_cfg.pixels_per_meter)
                dpy = oy + int(dy_m * floor_cfg.pixels_per_meter)
                pygame.draw.circle(screen, (95, 130, 175), (dpx, dpy), 4, 1)
            for st in ctrl.plan.strokes:
                if len(st.points) >= 2:
                    pts_px = [
                        (ox + int(p.x_m * floor_cfg.pixels_per_meter), oy + int(p.y_m * floor_cfg.pixels_per_meter))
                        for p in st.points
                    ]
                    pygame.draw.lines(screen, prim_colors.get(st.primitive_type, (75, 100, 135)), False, pts_px, 1)

        # Draw robot chassis
        bx, by = floor.m_to_px(bot.x_m, bot.y_m)
        r_px = int(round(bot_cfg.radius_m * floor_cfg.pixels_per_meter))
        pygame.draw.circle(screen, (52, 58, 74), (ox + bx, oy + by), r_px)
        pygame.draw.circle(
            screen,
            (0, 229, 255) if ctrl.state == MissionState.EXPLORE_SURFACE else (130, 140, 160),
            (ox + bx, oy + by),
            r_px,
            3,
        )

        # Heading indicator
        hx = ox + bx + int(round(math.cos(bot.theta) * r_px))
        hy = oy + by + int(round(math.sin(bot.theta) * r_px))
        pygame.draw.line(screen, (0, 229, 255), (ox + bx, oy + by), (hx, hy), 3)

        # Bottom camera FOV indicator
        cx_m, cy_m = bot.camera_pos
        cpx, cpy = floor.m_to_px(cx_m, cy_m)
        fov_half = int(round(bot_cfg.camera_fov_m * floor_cfg.pixels_per_meter / 2.0))
        pygame.draw.rect(
            screen,
            (255, 90, 60) if telemetry.edge_ahead else (0, 229, 255),
            (ox + cpx - fov_half // 2, oy + cpy - fov_half // 2, fov_half, fov_half),
            2 if telemetry.edge_ahead else 1,
        )

        # Rear nozzle indicator
        nx_m, ny_m = bot.nozzle_pos
        npx, npy = floor.m_to_px(nx_m, ny_m)
        pygame.draw.circle(
            screen, (255, 255, 255) if bot.nozzle_on else (120, 120, 130), (ox + npx, oy + npy), 6
        )

        # Visual-odometry estimated pose crosshair (magenta)
        if ctrl.est_x_m is not None and ctrl.est_y_m is not None:
            ex, ey = floor.m_to_px(ctrl.est_x_m, ctrl.est_y_m)
            pygame.draw.line(screen, (255, 110, 220), (ox + ex - 8, oy + ey), (ox + ex + 8, oy + ey), 1)
            pygame.draw.line(screen, (255, 110, 220), (ox + ex, oy + ey - 8), (ox + ex, oy + ey + 8), 1)

        # Right pane: Bottom Camera & Telemetry
        rx = 750
        screen.blit(font_lg.render("Bottom Camera Feed", True, (245, 183, 0)), (rx, 14))
        cam_big = cv2.resize(telemetry.annotated_bgr, (240, 240), interpolation=cv2.INTER_NEAREST)
        screen.blit(_bgr_to_surface(cam_big), (rx, 44))
        pygame.draw.rect(screen, (0, 229, 255), (rx, 44, 240, 240), 2)

        mapped_str = "Exploring from top-right..."
        if ctrl.discovered_bounds_m is not None:
            mw = ctrl.discovered_bounds_m[2] - ctrl.discovered_bounds_m[0]
            mh = ctrl.discovered_bounds_m[3] - ctrl.discovered_bounds_m[1]
            mapped_str = f"{mw:.2f}m x {mh:.2f}m"
        scale_str = f"{ctrl.safe_kolam_size_m:.2f}m" if ctrl.safe_kolam_size_m else "Pending"

        match_pct = 0.0
        if target_mask_ref["mask"] is not None:
            match_pct = 100.0 * compute_picture_match_dice(floor.flour_mask, target_mask_ref["mask"])
        rl_label = "RL Policy (PPO)" if (use_rl and ppo_model is not None) else ("Base (No Model)" if ppo_model is None else "Base Pure-Pursuit")

        mode_str = "Idle"
        if ctrl.state == MissionState.DRAW_STROKE and ctrl.plan and ctrl.stroke_idx < len(ctrl.plan.strokes):
            mode_str = ctrl.plan.strokes[ctrl.stroke_idx].primitive_type

        drift_cm = 100.0 * ctrl.pose_drift_m(bot)
        y_txt = 294
        lines = [
            (f"Pattern: {current_label}", (235, 235, 240)),
            (f"Controller: {rl_label}", (124, 227, 139) if (use_rl and ppo_model is not None) else (190, 200, 220)),
            (f"State: {ctrl.state.value} [{mode_str}] ({speed_mult}x)", (0, 229, 255)),
            (f"Mapped Area: {mapped_str}", (124, 227, 139)),
            (f"Auto Kolam Size: {scale_str}  |  Match: {match_pct:.1f}%", (245, 183, 0)),
            (f"Kolam Progress: {ctrl.draw_progress_percent:.1f}%", (245, 183, 0)),
            (f"Flour Hopper: {bot.flour_g:.1f} g", (235, 235, 240)),
            (f"VIO Drift: {drift_cm:.2f} cm  |  Edge: {'EDGE' if telemetry.edge_ahead else 'OK'}", (255, 110, 220)),
            (f"Optical Flow: ({telemetry.flow_dx_px:+.1f}, {telemetry.flow_dy_px:+.1f}) px", (170, 210, 255)),
        ]
        for text, color in lines:
            screen.blit(font_md.render(text, True, color), (rx, y_txt))
            y_txt += 24

        y_txt += 10
        screen.blit(font_lg.render("Controls", True, (245, 183, 0)), (rx, y_txt))
        y_txt += 24
        controls = [
            "SPACE : Pause / Resume",
            "P : Toggle Base / RL Policy",
            "T : Switch Terrain Size",
            "1 / 2 / 3 : Switch Sample Kolam",
            "O : Open Custom Kolam Photo",
            "F : Cycle Sim Speed (1x-8x)",
            "B : Toggle Blueprint Guide",
            "R : Reset Mission",
        ]
        for c in controls:
            screen.blit(font_sm.render(c, True, (185, 190, 205)), (rx, y_txt))
            y_txt += 20

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


if __name__ == "__main__":
    run_simulator()
