"""Tests for the Kolam dataset parameter tuner and Gymnasium RL environment."""

from gymnasium.utils.env_checker import check_env

from kolam_bot.rl.env import KolamDrawEnv
from kolam_guide.vision.dataset import load_kolam_dataset
from kolam_guide.vision.tuner import tune_analyzer_params


def test_analyzer_parameter_tuner_on_dataset() -> None:
    samples = load_kolam_dataset()
    assert len(samples) >= 5
    best_params, best_dice = tune_analyzer_params(samples[:3], iterations=4, seed=42)
    assert best_dice >= 0.70
    assert 1.0 <= best_params.clahe_clip <= 4.0


def test_kolam_draw_gym_env_checker() -> None:
    env = KolamDrawEnv(max_steps=100)
    check_env(env, warn=True, skip_render_check=True)
