"""Train a Residual PPO policy for high-accuracy Kolam drawing."""

from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import PPO

from kolam_bot.rl.env import KolamDrawEnv


def train_ppo(timesteps: int = 40000, save_path: str = "models/kolam_residual_ppo.zip") -> Path:
    """Train Residual PPO on KolamDrawEnv and save the model checkpoint."""
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    env = KolamDrawEnv()
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=64,
        n_epochs=8,
        gamma=0.99,
        verbose=1,
    )
    model.learn(total_timesteps=timesteps)
    model.save(str(out.with_suffix("")))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Residual PPO for KolamDrawEnv")
    parser.add_argument("--timesteps", type=int, default=40000)
    parser.add_argument("--save-path", type=str, default="models/kolam_residual_ppo.zip")
    args = parser.parse_args()
    path = train_ppo(timesteps=args.timesteps, save_path=args.save_path)
    print(f"Saved trained Residual PPO model to {path}")


if __name__ == "__main__":
    main()
