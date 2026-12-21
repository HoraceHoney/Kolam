"""Automated tests for the Kolam-drawing AI cleaning bot simulator."""

import numpy as np

from kolam_bot.config import BotConfig, FloorConfig
from kolam_bot.controller import MissionController, MissionState
from kolam_bot.planner import compile_kolam_mission
from kolam_bot.sim import FloorWorld, KolamBotSim
from kolam_bot.vision import BottomCameraProcessor
from kolam_guide.vision import analyze_kolam_image
from kolam_guide.vision.samples import SAMPLE_GENERATORS


def test_compile_mission_from_kolam_sample() -> None:
    img = SAMPLE_GENERATORS["3x3 Kambi Star"]()
    analysis = analyze_kolam_image(img)
    floor_cfg = FloorConfig()
    plan = compile_kolam_mission(analysis, floor_cfg, target_size_m=1.0)

    assert len(plan.dots_m) == 9
    assert len(plan.strokes) >= 1
    assert plan.total_draw_length_m > 1.0


def test_headless_clean_and_draw_mission() -> None:
    img = SAMPLE_GENERATORS["3x3 Kambi Star"]()
    analysis = analyze_kolam_image(img)
    floor_cfg = FloorConfig(pixels_per_meter=240)
    bot_cfg = BotConfig()
    plan = compile_kolam_mission(analysis, floor_cfg, target_size_m=0.9)

    floor = FloorWorld(floor_cfg, seed=123)
    bot = KolamBotSim(bot_cfg, x_m=plan.draw_bounds_m[0], y_m=plan.draw_bounds_m[1], theta=0.0)
    cam_ai = BottomCameraProcessor()
    ctrl = MissionController(plan)

    dt = 1.0 / 30.0
    world_bgr = floor.render_world_bgr()
    for step in range(4500):
        if step % 15 == 0:
            world_bgr = floor.render_world_bgr()
        tel = cam_ai.process_frame(bot.render_bottom_camera(floor, world_bgr=world_bgr))
        v_cmd, w_cmd, flow_gps = ctrl.compute_control(bot, tel, dt=dt)
        bot.step(dt, v_cmd, w_cmd, floor, flow_rate_gps=flow_gps)
        if ctrl.state == MissionState.DONE:
            break

    assert ctrl.state == MissionState.DONE
    assert ctrl.pose_drift_m(bot) < 0.10
    assert float(np.sum(floor.flour_mask)) > 100.0
    assert bot.flour_g < bot_cfg.flour_capacity_g


def test_terrain_discovery_and_autoscaling() -> None:
    import math

    img = SAMPLE_GENERATORS["3x3 Kambi Star"]()
    analysis = analyze_kolam_image(img)
    floor_cfg = FloorConfig(pixels_per_meter=240)
    bot_cfg = BotConfig()
    floor = FloorWorld(floor_cfg, seed=7, terrain_name="Narrow Doorstep (0.85 x 1.30m)")

    sx, sy = floor.top_right_spawn()
    bot = KolamBotSim(bot_cfg, x_m=sx, y_m=sy, theta=math.pi)
    cam_ai = BottomCameraProcessor()

    def on_mapped(_bounds, center, size):
        return compile_kolam_mission(analysis, floor_cfg, target_size_m=size, center_m=center)

    ctrl = MissionController(plan=None, on_terrain_mapped=on_mapped)
    assert ctrl.state == MissionState.EXPLORE_SURFACE

    dt = 1.0 / 60.0
    world_bgr = floor.render_world_bgr()
    for step in range(8500):
        if step % 15 == 0:
            world_bgr = floor.render_world_bgr()
        tel = cam_ai.process_frame(bot.render_bottom_camera(floor, world_bgr=world_bgr))
        v_cmd, w_cmd, flow_gps = ctrl.compute_control(bot, tel)
        bot.step(dt, v_cmd, w_cmd, floor, flow_rate_gps=flow_gps)
        if ctrl.state == MissionState.DONE:
            break

    assert ctrl.state == MissionState.DONE
    assert ctrl.pose_drift_m(bot) < 0.10
    assert ctrl.discovered_bounds_m is not None
    mw = ctrl.discovered_bounds_m[2] - ctrl.discovered_bounds_m[0]
    mh = ctrl.discovered_bounds_m[3] - ctrl.discovered_bounds_m[1]
    assert abs(mw - 0.85) < 0.18
    assert abs(mh - 1.30) < 0.18
    # Verify flour stays strictly inside the discovered slab
    outside_flour = float(np.sum(floor.flour_mask[~floor.drawable_mask]))
    assert outside_flour == 0.0
