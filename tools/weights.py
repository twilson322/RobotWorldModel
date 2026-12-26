"""Saves the eye, the painter, the world model and the agent for the C++ player: python3 -m
tools.weights <file>"""

import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from world.agent import Agent
from world.eye import Eye, Painter
from world.model import WorldModel


def numbers_of(part):
    """The weights of one part in the order in which src/network.h reads them."""
    if isinstance(part, nn.Linear):
        return [part.weight.T, part.bias]
    if isinstance(part, nn.Conv2d):
        return [part.weight.permute(2, 3, 1, 0), part.bias]
    if isinstance(part, (nn.LayerNorm, nn.GroupNorm)):
        return [part.weight, part.bias]
    if isinstance(part, nn.GRUCell):
        return [part.weight_ih.T, part.bias_ih, part.weight_hh.T, part.bias_hh]
    return [numbers for child in part.children() for numbers in numbers_of(child)]


def pack(eye, painter, model, agent):
    parts = [eye, painter, model.remember, model.move, model.reward, agent.actor]
    numbers = [n.detach().numpy().ravel() for part in parts for n in numbers_of(part)]
    return np.concatenate(numbers).astype("<f2")


def load(path="models/world.pt"):
    saved = torch.load(path, weights_only=True)
    parts = {"eye": Eye(), "painter": Painter(), "model": WorldModel(), "agent": Agent()}
    for name, part in parts.items():
        part.load_state_dict(saved[name])
    return [part.eval() for part in parts.values()]


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    Path(sys.argv[1]).write_bytes(pack(*load()).tobytes())
