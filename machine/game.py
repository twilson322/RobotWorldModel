"""One game: looks, thinks and moves, ten times a second.

Looking and thinking take almost a whole turn. So the player always decides one turn ahead: its own model of the world tells it what
the table will look like when its command begins."""

import numpy as np
import torch

from machine import table
from tools.weights import load
from world.train import Dreamer

HOME = np.zeros((1, 2), np.float32)


class Game:
    def __init__(self, view, weights="models/machine.pt"):
        torch.set_num_threads(3)
        eye, _, model, agent = load(weights)
        self.view, self.player = view, Dreamer(eye, model, agent)
        self.puck = self.ring = self.given = None
        self.command = HOME

    def picture(self, angles):
        """What the player learned to look at, with everything at its place and no shadows."""
        one = np.ones((1, 2))
        return table.draw(table.MachineTables(np.array([angles]), 0 * one, self.puck[None], 0 * one, self.ring[None], one[:, 0], 0 * one, 0 * one))

    @torch.no_grad()
    def turn(self, photo, angles):
        """Gets the photo and the angles at the moment when self.command began. Returns the command for the next turn."""
        found = self.view.find(photo)
        self.puck = self.puck if found["puck"] is None else found["puck"]  # hidden below the arm: it is where it was
        self.ring = self.ring if found["ring"] is None else found["ring"]
        if self.puck is None or self.ring is None:
            return HOME[0]
        self.player.act(self.picture(angles), self.given)
        self.given = self.command
        coming = self.player.model.dream(self.player.state, torch.from_numpy(self.command))
        self.command = self.player.agent.act(coming).numpy()
        return self.command[0]

    def won(self):
        return self.puck is not None and self.ring is not None and np.hypot(*(self.puck - self.ring)) < table.RING - table.PUCK / 2
