"""How well each player does in many new games, also when the table is different: python3 -m
study.games"""

import json
from pathlib import Path

import numpy as np
import torch

from tools.weights import load
from world import table
from world.direct import Direct, Player
from world.train import Dreamer, play, success

GAMES = 500
SEED = 4242


def dark(images):
    return (images * 0.6).astype(np.uint8)


def evening(images):
    return (images * np.array([1.0, 0.8, 0.5])).astype(np.uint8)


def noisy(images):
    noise = np.random.default_rng(0).normal(0, 20, images.shape)
    return np.clip(images + noise, 0, 255).astype(np.uint8)


# What is different, and how. Nobody trained for these.
CHANGES = {
    "As in training": {},
    "Slippery table": {"FRICTION": 0.3, "DRAG": 0.6},
    "Sticky table": {"FRICTION": 1.2, "DRAG": 2.4},
    "Slow motors": {"MOTOR_LAG": 0.16},
    "Darker camera": {"camera": dark},
    "Evening light": {"camera": evening},
    "Noisy camera": {"camera": noisy},
}


class Changed:
    """The table with other numbers, only inside of a `with` block."""

    def __init__(self, camera=None, **numbers):
        self.new = numbers | (
            {"draw": lambda tables, draw=table.draw: camera(draw(tables))} if camera else {}
        )

    def __enter__(self):
        self.old = {name: getattr(table, name) for name in self.new}
        self._apply(self.new)

    def __exit__(self, *_):
        self._apply(self.old)

    @staticmethod
    def _apply(numbers):
        for name, value in numbers.items():
            setattr(table, name, value)


def seconds_to_ring(rewards):
    """The time until the puck is in the ring and stays there. Only of games that end well."""
    inside = rewards == 1
    won = inside[:, -10:].all(1)
    outside = np.where(~inside[won], np.arange(rewards.shape[1]), -1).max(1)
    return float(np.median(outside + 1) * table.DECISION) if won.any() else None


def players():
    direct = Direct().eval()
    direct.load_state_dict(torch.load("models/direct.pt", weights_only=True))
    eye, _, model, agent = load()
    return {"dreamer": Dreamer(eye, model, agent), "direct": Player(direct), "wander": None}


def main():
    rows = []
    for name, player in players().items():
        for change, numbers in CHANGES.items():
            torch.manual_seed(0)
            with Changed(**numbers):
                rewards = play(np.random.default_rng(SEED), GAMES, player)[2]
            row = {"player": name, "change": change, "games": GAMES, "success": success(rewards)}
            rows.append(
                row | {"seconds": seconds_to_ring(rewards), "reward": float(rewards.mean())}
            )
            print(rows[-1], flush=True)
    Path("results/games.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
