"""How far a dream is from what really happens: python3 -m study.dreams"""

import json
from pathlib import Path

import numpy as np
import torch

from tools.weights import load
from world import table
from world.train import Dreamer, play

GAMES = 200
LOOKS = 10  # pictures that are seen before the eyes close
SEED = 777
CLOSE = 60  # how different a color may be from the one of the puck


def puck_in(images):
    """The middle of all pixels that look like the puck, in meters. NaN if there are none."""
    apart = np.abs(images.astype(np.float32) - table.COLORS["puck"]).sum(-1)
    inside = np.where(apart < CLOSE, 1.0, 0.0)
    total = inside.sum((-2, -1))
    x, y = ((inside * axis).sum((-2, -1)) for axis in (table._X, table._Y))
    with np.errstate(invalid="ignore"):
        return np.stack([x / total, y / total], -1)


@torch.no_grad()
def dream(eye, painter, model, images, commands):
    """What the model has in mind for each picture. It only sees the first ones."""
    minds, state = [], None
    for t in range(images.shape[1]):
        given = torch.from_numpy(commands[:, t])
        if t < LOOKS:
            dots = eye(torch.from_numpy(images[:, t]).permute(0, 3, 1, 2).float())
            state = model.see(state, given, dots) if t else model.begin(dots)
        else:
            state = model.dream(state, given)
        painted = painter(state.dots).permute(0, 2, 3, 1).numpy()
        minds.append(np.clip(painted, 0, 255).astype(np.uint8))
    return np.stack(minds, 1)


def main():
    torch.manual_seed(0)
    eye, painter, model, agent = load()
    images, commands, _ = play(
        np.random.default_rng(SEED), GAMES, Dreamer(eye, model, agent), explore=True
    )
    imagined = dream(eye, painter, model, images, commands)
    truth, guess = (np.stack([puck_in(game) for game in games]) for games in (images, imagined))
    still = np.repeat(truth[:, LOOKS - 1 : LOOKS], images.shape[1], 1)
    # Only games in which the puck is hit show whether the dream knows what a hit does.
    moved = np.linalg.norm(truth - still, axis=-1).max(1) > 0.2
    seconds = np.arange(images.shape[1] - LOOKS + 1) * table.DECISION

    def miss(places):
        return (100 * np.nanmedian(np.linalg.norm(places - truth, axis=-1)[moved], 0))[LOOKS - 1 :]

    result = {
        "seconds": seconds.round(1).tolist(),
        "games": int(moved.sum()),
        "dream": miss(guess).round(2).tolist(),
        "still": miss(still).round(2).tolist(),
        "no puck": float(np.isnan(guess[moved, LOOKS:, 0]).mean()),
    }
    print(
        {name: values if np.isscalar(values) else values[::10] for name, values in result.items()}
    )
    Path("results/dreams.json").write_text(json.dumps(result))


if __name__ == "__main__":
    main()
