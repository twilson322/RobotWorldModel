"""A robot arm above a table, a puck and a ring. The arm has two joints and sees everything through
one small camera. All functions work on many tables at once: the first axis of each array is the
table."""

from dataclasses import dataclass, replace

import numpy as np

LINKS = (0.85, 0.75)  # m, from the shoulder to the elbow and to the paddle
SHOULDER = np.array([0.0, -1.15])
EDGE = 1.0  # m, from the middle of the table to each wall
PADDLE, PUCK, RING = 0.11, 0.10, 0.22  # m, radii
FASTEST = np.array([1.4, 1.9])  # rad/s for a command of 1
MOTOR_LAG = 0.08  # s
BOUNCE_WALL, BOUNCE_PADDLE = 0.6, 0.2  # share of the speed that is left
FRICTION, DRAG = 0.6, 1.2  # m/s2 and 1/s
DECISION, STEPS = 0.1, 20  # s between commands, and small steps in between
ELBOW = (0.25, 2.75)  # rad, the elbow only bends one way
SHOULDER_RANGE = (0.15, np.pi - 0.05)
PIXELS = 64


@dataclass
class Tables:
    joints: np.ndarray  # rad
    rates: np.ndarray  # rad/s
    puck: np.ndarray  # m
    speed: np.ndarray  # m/s
    ring: np.ndarray  # m

    def __len__(self):
        return len(self.joints)


def elbows(joints):
    first = joints[:, 0]
    return SHOULDER + LINKS[0] * np.column_stack([np.cos(first), np.sin(first)])


def paddles(joints):
    both = joints[:, 0] - joints[:, 1]
    return elbows(joints) + LINKS[1] * np.column_stack([np.cos(both), np.sin(both)])


def paddle_speeds(joints, rates):
    first, both = joints[:, 0], joints[:, 0] - joints[:, 1]
    turn = rates[:, 0] - rates[:, 1]
    upper = LINKS[0] * rates[:, :1] * np.column_stack([-np.sin(first), np.cos(first)])
    return upper + LINKS[1] * turn[:, None] * np.column_stack([-np.sin(both), np.cos(both)])


def start(dice, count):
    """New tables, with the puck and the ring at places that the arm can reach."""
    joints = dice.uniform([0.6, 0.9], [2.4, 2.2], (count, 2))
    puck = dice.uniform([-0.7, -0.45], [0.7, 0.5], (count, 2))
    ring = dice.uniform([-0.7, -0.4], [0.7, 0.7], (count, 2))
    again = np.linalg.norm(puck - ring, axis=1) < 0.5
    ring[again] = -np.sign(puck[again] + 1e-9) * dice.uniform(0.3, 0.6, (again.sum(), 2))
    still = np.zeros((count, 2))
    tables = Tables(joints, still, puck, still.copy(), ring)
    return replace(tables, puck=_out_of_paddle(tables))


def _out_of_paddle(tables):
    apart = tables.puck - paddles(tables.joints)
    distance = np.linalg.norm(apart, axis=1, keepdims=True)
    least = PADDLE + PUCK
    pushed = paddles(tables.joints) + apart / np.maximum(distance, 1e-9) * least
    return np.where(distance < least, pushed, tables.puck)


def step(tables, commands):
    """What the tables look like one decision later. Commands go from -1 to 1 for each joint."""
    time = DECISION / STEPS
    wanted = np.clip(commands, -1, 1) * FASTEST
    joints, rates, puck, speed = tables.joints, tables.rates, tables.puck, tables.speed
    for _ in range(STEPS):
        rates = rates + (wanted - rates) * time / MOTOR_LAG
        joints = joints + rates * time
        for joint, (low, high) in enumerate((SHOULDER_RANGE, ELBOW)):
            outside = (joints[:, joint] < low) | (joints[:, joint] > high)
            joints[:, joint] = np.clip(joints[:, joint], low, high)
            rates[outside, joint] = 0
        size = np.linalg.norm(speed, axis=1, keepdims=True)
        slower = np.maximum(size - (FRICTION + DRAG * size) * time, 0)
        speed = speed * slower / np.maximum(size, 1e-9)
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
    return Tables(joints, rates, puck, speed, tables.ring)


def rewards(tables):
    """1 while the puck is in the ring, and less the farther it is."""
    distance = np.linalg.norm(tables.puck - tables.ring, axis=1)
    return np.where(distance < RING - PUCK / 2, 1.0, 0.5 * np.exp(-2 * distance)).astype(np.float32)


COLORS = {
    "table": (232, 220, 196),
    "ring": (214, 69, 65),
    "puck": (32, 52, 74),
    "arm": (240, 163, 48),
    "paddle": (24, 126, 120),
}
_axis = (np.arange(PIXELS) + 0.5) / PIXELS * 2 - 1
_X, _Y = np.meshgrid(_axis * 1.05, -_axis * 1.05)  # m, the camera sees a bit more than the table


def _to_segment(begin, end):
    """The distance of every pixel to a line."""
    along = end - begin
    share = ((_X - begin[:, 0, None, None]) * along[:, 0, None, None]) + (
        (_Y - begin[:, 1, None, None]) * along[:, 1, None, None]
    )
    share = np.clip(share / (along**2).sum(1)[:, None, None], 0, 1)
    dx = _X - begin[:, 0, None, None] - share * along[:, 0, None, None]
    dy = _Y - begin[:, 1, None, None] - share * along[:, 1, None, None]
    return np.hypot(dx, dy)


def _to_point(point):
    return np.hypot(_X - point[:, 0, None, None], _Y - point[:, 1, None, None])


def draw(tables):
    """What the camera sees: tables, rows, columns, colors."""
    blur = 2.1 / PIXELS  # m, the width of one pixel
    image = np.broadcast_to(
        np.array(COLORS["table"], np.float32), (len(tables), PIXELS, PIXELS, 3)
    ).copy()

    def paint(name, inside):
        share = np.clip(inside / blur + 0.5, 0, 1)[..., None].astype(np.float32)
        image[:] = image * (1 - share) + share * np.array(COLORS[name], np.float32)

    ring = _to_point(tables.ring)
    paint("ring", 0.035 - np.abs(ring - RING))
    paint("puck", PUCK - _to_point(tables.puck))
    elbow, paddle = elbows(tables.joints), paddles(tables.joints)
    paint("arm", 0.05 - _to_segment(np.broadcast_to(SHOULDER, elbow.shape), elbow))
    paint("arm", 0.04 - _to_segment(elbow, paddle))
    paint("paddle", PADDLE - _to_point(paddle))
    return image.astype(np.uint8)
