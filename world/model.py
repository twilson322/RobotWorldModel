"""Learns how the dots move after each command, and what is worth a reward.

It keeps a memory of what happened. With open eyes it hears where the dots are, and with closed eyes
it goes on with its own expectation: a dream."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .eye import NUMBERS

COMMANDS = 2
MEMORY = 256
HIDDEN = 256
PIECES, PIECE = 6, 8  # dreams for each game in training, and how many decisions they last
FEWEST_SEEN = 3  # moments before such a dream begins, so that speeds are known


def layers(*sizes):
    """Fully connected layers with a norm and a curve after each one but the last."""
    parts = []
    for k, (inputs, outputs) in enumerate(zip(sizes, sizes[1:], strict=False)):
        parts.append(nn.Linear(inputs, outputs))
        if k < len(sizes) - 2:
            parts += [nn.LayerNorm(outputs), nn.SiLU()]
    return nn.Sequential(*parts)


class State(NamedTuple):
    memory: torch.Tensor
    dots: torch.Tensor  # where the dots are, or where the model thinks that they are

    def joined(self):
        return torch.cat(self, -1)


class WorldModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.remember = nn.GRUCell(NUMBERS + COMMANDS, MEMORY)
        self.move = layers(MEMORY + NUMBERS, HIDDEN, HIDDEN, NUMBERS)
        self.reward = layers(NUMBERS, HIDDEN, HIDDEN, 1)

    @staticmethod
    def begin(dots):
        """The first look. There is nothing to remember yet."""
        return State(torch.zeros(len(dots), MEMORY), dots)

    def dream(self, state, command):
        """One decision further, without looking."""
        memory = self.remember(torch.cat([state.dots, command], -1), state.memory)
        return State(memory, state.dots + 0.1 * self.move(torch.cat([memory, state.dots], -1)))

    def see(self, state, command, dots):
        """One decision further, and then a look."""
        return State(self.dream(state, command).memory, dots)

    def loss(self, dots, commands, rewards):
        """`commands[:, t]` came before `dots[:, t]`. First the model looks at everything, and then
        it has to dream short pieces that begin at random moments."""
        states = [self.begin(dots[:, 0])]
        for t in range(1, dots.shape[1]):
            states.append(self.see(states[-1], commands[:, t], dots[:, t]))
        states = State(*(torch.stack(parts, 1) for parts in zip(*states, strict=True)))
        guessed = self.reward(states.dots)[..., 0]

        games = torch.arange(len(dots)).repeat(PIECES)
        begins = torch.randint(FEWEST_SEEN - 1, dots.shape[1] - PIECE, (len(games),))
        state = State(states.memory[games, begins], states.dots[games, begins])
        missed = []
        for k in range(1, PIECE + 1):
            state = self.dream(state, commands[games, begins + k])
            missed.append(F.smooth_l1_loss(state.dots, dots[games, begins + k], beta=0.02))
        parts = {
            "dots": 100 * torch.stack(missed).mean(),
            "reward": 10 * F.mse_loss(guessed, rewards),
        }
        return sum(parts.values()), {name: part.detach() for name, part in parts.items()}, states
