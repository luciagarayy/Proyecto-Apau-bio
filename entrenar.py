from __future__ import annotations

import argparse
from pathlib import Path
import time
import gymnasium as gym
import numpy as np
import pandas as pd

from dqn import DQNAgent
from nsa import NSAConfig, NSANoveltyDetector


def linear_epsilon(episode: int, episodes: int, eps_start: float, eps_end: float) -> float:
    fraction = min(1.0, episode / max(1, int(0.7 * episodes)))
    return eps_start + fraction * (eps_end - eps_start)


def train(args: argparse.Namespace) -> pd.DataFrame:
    rng = np.random.default_rng(args.seed)
    env = gym.make("MountainCar-v0")
    env.action_space.seed(args.seed)

    agent = DQNAgent(
        state_dim=2,
        action_dim=env.action_space.n,
        learning_rate=args.learning_rate,
        gamma=args.gamma,
        batch_size=args.batch_size,
        hidden_dim=args.hidden_dim,
        seed=args.seed,
    )

    nsa = None
    if args.mode == "hybrid":
        nsa = NSANoveltyDetector(
            NSAConfig(
                detector_radius=args.detector_radius,
                self_radius=args.self_radius,
                novelty_bonus=args.novelty_bonus,
                max_self_size=args.max_self_size,
                max_detectors=args.max_detectors,
                epsilon_novelty_boost=args.epsilon_novelty_boost,
            ),
            rng,
        )

    rows = []
    global_step = 0
    start_time = time.perf_counter()
    for episode in range(args.episodes):
        state, _ = env.reset(seed=args.seed + episode)
        episode_return = 0.0
        shaped_return = 0.0
        losses = []
        novelty_count = 0.0
        self_size = 0.0

        for step in range(args.max_steps):
            epsilon = linear_epsilon(episode, args.episodes, args.eps_start, args.eps_end)
            if nsa is not None:
                preview_novelty = nsa.preview_novelty(state)
                epsilon = min(1.0, epsilon + nsa.epsilon_boost(preview_novelty))

            action = agent.act(state, epsilon)
            next_state, env_reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            bonus = 0.0
            metrics = {
                "nsa_novelty": 0.0,
                "nsa_detectors": 0.0,
                "nsa_self_size": 0.0,
                "nsa_fire_rate": 0.0,
                "nsa_mean_energy": 0.0,
                "nsa_time": 0.0,
            }
            if nsa is not None:
                bonus, metrics = nsa.score_and_update(next_state)

            reward = float(env_reward + bonus)
            agent.remember(state, action, reward, next_state, done)
            loss = agent.update()

            episode_return += float(env_reward)
            shaped_return += reward
            losses.append(loss)
            novelty_count += metrics["nsa_novelty"]
            self_size = metrics["nsa_self_size"]
            global_step += 1
            state = next_state
            if done:
                break

        elapsed = time.perf_counter() - start_time
        rows.append(
            {
                "mode": args.mode,
                "seed": args.seed,
                "episode": episode,
                "total_steps": global_step,
                "return": episode_return,
                "shaped_return": shaped_return,
                "exploration_rate": epsilon,
                "novelty_count": novelty_count,
                "nsa_self_size": self_size,
                "nsa_time": 0.0 if nsa is None else nsa.total_time,
                "wall_time": elapsed,
                "learning_rate": args.learning_rate,
                "novelty_radius": args.detector_radius,
                "max_self_size": args.max_self_size,
            }
        )

    env.close()
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["hybrid", "baseline"], default="hybrid")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--output", type=Path, default=Path("logs/run.csv"))
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--eps-start", type=float, default=1.0)
    parser.add_argument("--eps-end", type=float, default=0.05)
    parser.add_argument("--detector-radius", type=float, default=0.16)
    parser.add_argument("--self-radius", type=float, default=0.07)
    parser.add_argument("--novelty-bonus", type=float, default=0.25)
    parser.add_argument("--max-self-size", type=int, default=400)
    parser.add_argument("--max-detectors", type=int, default=250)
    parser.add_argument("--epsilon-novelty-boost", type=float, default=0.08)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df = train(args)
    df.to_csv(args.output, index=False)
    print(f"Saved {args.output} with {len(df)} episodes")
