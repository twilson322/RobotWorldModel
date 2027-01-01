"""The table of the machine: like world/table.py, but with what the machine cannot avoid.

The machine is half as large. All times are the same, so in these larger units only friction is
twice as high. The puck slides on three small pads without air below it, the paddle has to stay
between the walls, the camera hangs above the middle and sees the arm larger the higher it is, and
every table is a little different."""

from dataclasses import dataclass

import numpy as np

from world import table
from world.table import (
    BOUNCE_PADDLE,
    BOUNCE_WALL,
    COLORS,
    DECISION,
    EDGE,
    ELBOW,
    FASTEST,
    LINKS,
    MOTOR_LAG,
    PADDLE,
    PIXELS,
    PUCK,
    RING,
    SHOULDER,
    SHOULDER_RANGE,
    STEPS,
    Tables,
    elbows,
    paddle_speeds,
    paddles,
)

FRICTION = (1.3, 3.0)  # m/s2, from the smoothest to the roughest table
CAMERA, UPPER_HIGH, LOWER_HIGH = 2.84, 0.27, 0.20  # m above the table
UPPER_HALF, LOWER_HALF = 0.054, 0.025  # m, half of the widths of the arm
SHIFT = 0.02  # m, how badly the camera is aimed
LIGHT, NOISE = 0.15, 6.0  # how uneven the light is, and the noise of a pixel
KEEP = 0.88  # m that the paddle may go from the middle
SOFT = 6.0  # 1/s, how gently it stops there
MOST = 2.5  # rad/s


@dataclass
class MachineTables(Tables):
    friction: np.ndarray  # m/s2
    shift: np.ndarray  # m
    light: np.ndarray  # how much brighter one side is, for right and up


def _conditions(dice, count):
    return (
        dice.uniform(*FRICTION, count),
        dice.uniform(-SHIFT, SHIFT, (count, 2)),
        dice.uniform(-LIGHT, LIGHT, (count, 2)),
    )


_first_places = table.start


def start(dice, count):
    """New tables whose paddle is between the walls."""
    many = _first_places(dice, 4 * count)
    fits = np.flatnonzero((np.abs(paddles(many.joints)) < KEEP).all(1))[:count]
    parts = (many.joints, many.rates, many.puck, many.speed, many.ring)
    return MachineTables(*(part[fits] for part in parts), *_conditions(dice, count))


def _between_walls(joints, rates):
    """Takes away the part of the speed that would bring the paddle into a wall."""
    first, both = joints[:, 0], joints[:, 0] - joints[:, 1]
    turns = np.empty((len(joints), 2, 2))
    turns[:, 0, 1], turns[:, 1, 1] = LINKS[1] * np.sin(both), -LINKS[1] * np.cos(both)
    turns[:, 0, 0] = -LINKS[0] * np.sin(first) - turns[:, 0, 1]
    turns[:, 1, 0] = LINKS[0] * np.cos(first) - turns[:, 1, 1]
    speed = (turns @ rates[..., None])[..., 0]
    place = paddles(joints)
    kept = np.clip(speed, SOFT * (-KEEP - place), SOFT * (KEEP - place))
    near = np.abs(kept - speed).max(1) > 1e-12
    rates = rates.copy()
    solved = np.linalg.solve(turns[near], kept[near][..., None])[..., 0]
    rates[near] = np.clip(solved, -MOST, MOST)
    return rates


def step(tables, commands):
    """What the tables look like one decision later. Commands go from -1 to 1 for each joint."""
    time = DECISION / STEPS
    wanted = np.clip(commands, -1, 1) * FASTEST
    joints, rates, puck, speed = tables.joints, tables.rates, tables.puck, tables.speed
    slowing = tables.friction[:, None] * time
    for _ in range(STEPS):
        rates = _between_walls(joints, rates + (wanted - rates) * time / MOTOR_LAG)
        joints = joints + rates * time
        for joint, (low, high) in enumerate((SHOULDER_RANGE, ELBOW)):
            outside = (joints[:, joint] < low) | (joints[:, joint] > high)
            joints[:, joint] = np.clip(joints[:, joint], low, high)
            rates[outside, joint] = 0
        size = np.linalg.norm(speed, axis=1, keepdims=True)
        speed = speed * np.maximum(size - slowing, 0) / np.maximum(size, 1e-9)
        puck = puck + speed * time

        apart = puck - paddles(joints)
        distance = np.linalg.norm(apart, axis=1, keepdims=True)
        away = apart / np.maximum(distance, 1e-9)
        closing = ((speed - paddle_speeds(joints, rates)) * away).sum(1, keepdims=True)
        touching = distance < PADDLE + PUCK
        speed = np.where(
            touching & (closing < 0), speed - (1 + BOUNCE_PADDLE) * closing * away, speed
        )
        puck = np.where(touching, paddles(joints) + away * (PADDLE + PUCK), puck)

        limit = EDGE - PUCK
        hits = np.abs(puck) > limit
        speed = np.where(hits & (puck * speed > 0), -BOUNCE_WALL * speed, speed)
        puck = np.clip(puck, -limit, limit)
    return MachineTables(
        joints, rates, puck, speed, tables.ring, tables.friction, tables.shift, tables.light
    )


def draw(tables):
    """What the camera sees: tables, rows, columns, colors."""
    blur = 2.1 / PIXELS  # m, the width of one pixel
    count = len(tables)
    image = np.broadcast_to(np.array(COLORS["table"], np.float32), (count, PIXELS, PIXELS, 3))
    image = image.copy()

    def paint(name, inside):
        share = np.clip(inside / blur + 0.5, 0, 1)[..., None].astype(np.float32)
        image[:] = image * (1 - share) + share * np.array(COLORS[name], np.float32)

    def segment(begin, end):
        return table._to_segment(begin + tables.shift, end + tables.shift)

    def point(place):
        return table._to_point(place + tables.shift)

    upper, lower = CAMERA / (CAMERA - UPPER_HIGH), CAMERA / (CAMERA - LOWER_HIGH)
    elbow, paddle = elbows(tables.joints), paddles(tables.joints)
    paint("ring", 0.035 - np.abs(point(tables.ring) - RING))
    paint("puck", PUCK - point(tables.puck))
    paint("paddle", PADDLE - point(paddle))
    paint("arm", LOWER_HALF * lower - segment(elbow * lower, paddle * lower))
    shoulder = np.broadcast_to(SHOULDER, elbow.shape)
    paint("arm", UPPER_HALF * upper - segment(shoulder * upper, elbow * upper))

    right, up = tables.light[:, 0, None, None], tables.light[:, 1, None, None]
    image *= (1 + right * table._X + up * table._Y)[..., None]
    seed = int(np.abs(tables.puck).sum() * 1e6) % 2**32
    noise = np.random.default_rng(seed).normal(0, NOISE, image.shape).astype(np.float32)
    return np.clip(image + noise, 0, 255).astype(np.uint8)


def use():
    """From now on, everything in world/ plays on the machine's table."""
    table.start, table.step, table.draw = start, step, draw
