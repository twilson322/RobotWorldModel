"""Plays many games with drawn photos instead of a camera: python3 -m machine.test_player [games]

The photos have shadows, uneven light, noise, an arm of metal and carbon that hides things, and a camera that hangs a little crooked.
The player gets nothing but these photos and the angles that the board would report."""

import sys
from dataclasses import fields, replace

import numpy as np
from machine.game import Game
from machine.view import View

from machine import table
from world.table import rewards
from world.train import LENGTH

WIDE, HIGH, FOCUS = 1152, 864, 1070.0  # points of the photo
COLORS = {"table": (196, 186, 165), "ring": (176, 58, 52), "puck": (40, 62, 108), "plate": (170, 172, 176), "tube": (58, 59, 62), "paddle": (34, 110, 104), "floor": (120, 112, 104)}
SHADOW = np.array([0.03, 0.02])
NOISE = 5.0


def crooked(dice):
    """Where the camera hangs, and how it is turned."""
    a, b, c = np.radians(dice.uniform(-1.5, 1.5, 3))
    turns = [np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]), np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]]), np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])]
    return np.array([*dice.uniform(-0.02, 0.02, 2), table.CAMERA]), turns[0] @ turns[1] @ turns[2]


class Studio:
    def __init__(self, dice):
        self.dice, (self.at, self.turn) = dice, crooked(dice)
        u, v = np.meshgrid(np.arange(WIDE) - WIDE / 2 + 0.5, np.arange(HIGH) - HIGH / 2 + 0.5)
        self.rays = np.stack([u / FOCUS, -v / FOCUS, -np.ones_like(u)], -1) @ self.turn.T
        slope = dice.uniform(-0.15, 0.15, 2)
        ground = self.on(0.0)
        self.light = (1 + slope[0] * ground[..., 0] + slope[1] * ground[..., 1])[..., None] * dice.uniform(0.85, 1.1)

    def on(self, high):
        """Which place each point of the photo shows at this height."""
        return self.at[:2] + self.rays[..., :2] * ((high - self.at[2]) / self.rays[..., 2:])

    def spot(self, x, z):
        ray = (np.array([x, z, 0.0]) - self.at) @ self.turn
        return WIDE / 2 + FOCUS * ray[0] / -ray[2], HIGH / 2 - FOCUS * ray[1] / -ray[2]

    def photo(self, tables):
        joints = tables.joints
        elbow, paddle, puck, ring = (place[0] for place in (table.elbows(joints), table.paddles(joints), tables.puck, tables.ring))
        ground = self.on(0.0)
        picture = np.where((np.abs(ground) < 1).all(-1)[..., None], COLORS["table"], COLORS["floor"]).astype(np.float32)

        def far(high, begin, end=None):
            places = self.on(high) - begin
            if end is not None:
                line = end - begin
                places = places - np.clip((places @ line) / (line @ line), 0, 1)[..., None] * line
            return np.hypot(places[..., 0], places[..., 1])

        picture[np.abs(far(0.0, ring) - table.RING) < 0.035] = COLORS["ring"]
        for dark in (far(0.0, puck + SHADOW) < table.PUCK, far(0.0, elbow + 3 * SHADOW, paddle + 3 * SHADOW) < table.LOWER_HALF, far(0.0, paddle + SHADOW) < table.PADDLE):
            picture[dark] *= 0.72
        picture[far(0.024, puck) < table.PUCK] = COLORS["puck"]
        picture[far(0.03, paddle) < table.PADDLE] = COLORS["paddle"]
        picture[far(table.LOWER_HIGH, elbow, paddle) < table.LOWER_HALF] = COLORS["tube"]
        picture[far(table.UPPER_HIGH, table.SHOULDER, elbow) < table.UPPER_HALF] = COLORS["plate"]
        noisy = picture * self.light + self.dice.normal(0, NOISE, picture.shape)
        return np.clip(noisy, 0, 255).astype(np.uint8)

    def view(self):
        """What somebody would click who aims 2 points wrong."""
        corners = [np.add(self.spot(*corner), self.dice.normal(0, 2, 2)).tolist() for corner in ((-1, 1), (1, 1), (1, -1), (-1, -1))]
        return View(corners, {name: COLORS[name] for name in ("table", "puck", "ring")})


def one_table(dice):
    many = table.start(dice, 8)
    return replace(many, **{field.name: getattr(many, field.name)[:1] for field in fields(many)})


def main(games=40):
    table.use()
    dice = np.random.default_rng(7)
    won, missed, lost, turns = 0, [], 0, 0
    for _ in range(games):
        studio, tables = Studio(dice), one_table(dice)
        game, inside = Game(studio.view()), 0
        command = np.zeros(2, np.float32)
        for _ in range(LENGTH):
            photo = studio.photo(tables)
            found = game.view.find(photo)
            turns += 1
            if found["puck"] is None:
                lost += 1
            else:
                missed.append(np.hypot(*(found["puck"] - tables.puck[0])) * 500)
            following = game.turn(photo, tables.joints[0])
            inside = inside + 1 if rewards(tables)[0] == 1 else 0
            tables, command = table.step(tables, command[None]), following
        won += inside >= 10
    print(f"{won} of {games} games end with the puck in the ring")
    print(f"the puck is {np.mean(missed):.1f} mm from where the program sees it, 95 of 100 times within {np.percentile(missed, 95):.1f} mm, and hidden in {100 * lost / turns:.1f} of 100 photos")


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:]))
