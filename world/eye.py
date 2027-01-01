"""Learns to watch a few dots instead of 12,288 numbers: python3 -m world.eye [minutes]

Nobody says where the dots should be. The eye places them, the painter has to draw the picture again
from the dots alone, and so the dots end up on the things that move. The idea is from Jakab and
others (2018)."""

import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .table import COLORS, PIXELS

DOTS = 16
NUMBERS = 2 * DOTS  # a place on the picture for each dot, from -1 to 1
FINE = PIXELS // 2  # the side of the maps on which dots are found and drawn
WIDTH = 24  # channels
DOT_SIZE = 0.075  # on the same scale as the places
FAST = torch.channels_last  # the order of numbers that processors like for pictures
BATCH = 64


def mix(inputs, outputs, stride=1):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 5, stride, 2), nn.GroupNorm(1, outputs), nn.SiLU()
    )


def even_light(images):
    """Makes the table look the same in every light, like the automatic exposure of a camera. Most
    of a picture is table, so the middle value of each color is the table's."""
    table = images.flatten(-2).median(-1).values.clamp(min=1)
    wanted = torch.tensor(COLORS["table"], dtype=images.dtype)
    return (images * (wanted / table)[..., None, None]).clamp(max=255)


class Eye(nn.Module):
    """Pictures with colors from 0 to 255 in, places of dots out."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            mix(3, WIDTH, 2), mix(WIDTH, WIDTH), mix(WIDTH, WIDTH), nn.Conv2d(WIDTH, DOTS, 1)
        )
        self.register_buffer("axis", (torch.arange(FINE) + 0.5) / FINE * 2 - 1)

    def forward(self, images):
        maps = self.layers(
            (even_light(images) / 255.0 - 0.5).contiguous(memory_format=FAST)
        ).float()
        chances = maps.flatten(2).softmax(-1).unflatten(-1, (FINE, FINE))
        x, y = (chances.sum(2) * self.axis).sum(-1), (chances.sum(3) * self.axis).sum(-1)
        return torch.stack([x, y], -1).flatten(1)


class Painter(nn.Module):
    """Places of dots in, a picture with colors from 0 to 255 out."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(mix(DOTS, WIDTH), mix(WIDTH, WIDTH), mix(WIDTH, WIDTH))
        self.finish = nn.Conv2d(WIDTH, 3 * 4, 3, 1, 1)
        self.register_buffer("axis", (torch.arange(FINE) + 0.5) / FINE * 2 - 1)

    def forward(self, numbers):
        x, y = numbers.unflatten(-1, (DOTS, 2)).unbind(-1)
        across = torch.exp(-(((self.axis - x[..., None]) / DOT_SIZE) ** 2))
        down = torch.exp(-(((self.axis - y[..., None]) / DOT_SIZE) ** 2))
        dots = (down[..., None] * across[..., None, :]).contiguous(memory_format=FAST)
        return 255 * (F.pixel_shuffle(self.finish(self.layers(dots)), 2) + 0.5)


def importance(images):
    """The puck fills 1% of a picture. Pixels that do not look like the table count more, or nobody
    cares about it."""
    table = images.flatten(-2).median(-1).values[..., None, None]
    return 1 + 9 * ((images - table).abs().sum(-3) > 75).float()


def redraw_loss(eye, painter, images):
    misses = (((painter(eye(images)) - images) / 255) ** 2).sum(-3)
    return (misses * importance(images)).mean((-2, -1)).mean()


def learn_to_see(dice, pictures, minutes, parts=None, rate=2e-3):
    """Trains an eye and a painter on pictures of any games: count, rows, columns, colors. They can
    start from an earlier pair."""
    parts = parts or (Eye(), Painter())
    eye, painter = (part.to(memory_format=FAST).requires_grad_() for part in parts)
    learner = torch.optim.Adam([*eye.parameters(), *painter.parameters()], rate)
    begin, step = time.time(), 0
    while (progress := (time.time() - begin) / (60 * minutes)) < 1:
        for group in learner.param_groups:
            group["lr"] = rate * (0.02 + 0.98 * (1 - progress))
        images = torch.from_numpy(pictures[np.sort(dice.integers(0, len(pictures), BATCH))])
        images = images.permute(0, 3, 1, 2).float()
        with torch.autocast("cpu", torch.bfloat16):
            loss = redraw_loss(eye, painter, images)
        learner.zero_grad()
        loss.backward()
        learner.step()
        if step % 250 == 0:
            print(
                f"eye  {60 * minutes * progress:6.0f} s  step {step}  loss {loss.item():.4f}",
                flush=True,
            )
        step += 1
    return eye.eval().requires_grad_(False), painter.eval().requires_grad_(False)


if __name__ == "__main__":
    from .train import FIRST_GAMES, play

    random = np.random.default_rng(0)
    torch.manual_seed(0)
    images, _, _ = play(random, FIRST_GAMES // 3)
    parts = learn_to_see(
        random, images.reshape(-1, *images.shape[2:]), *(float(m) for m in sys.argv[1:] or ["3"])
    )
    torch.save([part.state_dict() for part in parts], "/tmp/eye.pt")
