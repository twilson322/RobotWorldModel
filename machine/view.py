"""Finds the puck and the ring in a photo of the table.

The camera hangs 1.42 m above the middle of the table. Places are in the units of the simulation: one unit is half a meter, and the
table reaches from -1 to 1. The arm is not looked for, because the board knows the angles of both motors better than a photo."""

import json
from pathlib import Path

import numpy as np

CAMERA = 2.84  # units above the table
PUCK, PUCK_HIGH, RING, RING_WIDE = 0.10, 0.024, 0.22, 0.035
GRID, REACH = 128, 1.05  # the flat picture, and how far it reaches from the middle
FINE = 3  # photo points for each point of the flat picture, in both directions
STEP = 2 * REACH / GRID
OTHERS = ((24, 126, 120), (240, 240, 240), (150, 150, 150), (60, 60, 62))  # paddle, and metal from bright to black
SURE = 0.45  # share of the shape that has to be seen


def flattening(corners):
    """The matrix that turns places on the table into places in the photo. corners: where the photo shows the corners of the table, as
    seen from the arm: far left, far right, near right, near left."""
    rows, right = [], []
    for (x, z), (u, v) in zip(((-1, 1), (1, 1), (1, -1), (-1, -1)), corners, strict=True):
        rows += [[x, z, 1, 0, 0, 0, -u * x, -u * z], [0, 0, 0, x, z, 1, -v * x, -v * z]]
        right += [u, v]
    return np.append(np.linalg.solve(np.array(rows, float), right), 1).reshape(3, 3)


def looks(colors):
    """Colors as a hue that does not change with the light, and a little of the brightness."""
    colors = np.asarray(colors, np.float32) + 4
    bright = colors.mean(-1, keepdims=True)
    return np.concatenate([(colors / bright)[..., :2], 0.25 * np.log(bright)], -1)


def shape(inside):
    """A shape as a wave pattern, so that it can be looked for everywhere at once."""
    axis = np.fft.fftfreq(GRID, 1 / GRID) * STEP
    distance = np.hypot(axis[:, None], axis[None, :])
    mask = np.clip(inside(distance) / STEP + 0.5, 0, 1)
    return np.fft.rfft2(mask), mask.sum()


class View:
    def __init__(self, corners, colors):
        """colors: what the photo shows for the table, the puck and the ring."""
        axis = (np.arange(GRID * FINE) + 0.5) / FINE * STEP - REACH
        x, z = np.meshgrid(axis, -axis)
        u, v, w = np.tensordot(flattening(corners), np.stack([x, z, np.ones_like(x)]), 1)
        self.columns, self.rows = np.rint(u / w).astype(int), np.rint(v / w).astype(int)
        self.known = looks(np.array([colors["table"], colors["puck"], colors["ring"], *OTHERS]))
        self.puck, self.ring = shape(lambda d: PUCK - d), shape(lambda d: RING_WIDE - np.abs(d - RING))

    @classmethod
    def load(cls, path="view.json"):
        return cls(**json.loads(Path(path).read_text()))

    def flat(self, photo):
        """The table seen straight from above."""
        height, width = photo.shape[:2]
        points = photo[np.clip(self.rows, 0, height - 1), np.clip(self.columns, 0, width - 1)]
        return points.reshape(GRID, FINE, GRID, FINE, 3).mean((1, 3), dtype=np.float32)

    def _place(self, mask, pattern):
        """The place where a shape covers the most of a mask, and the share of it that is seen there."""
        waves, size = pattern
        cover = np.fft.irfft2(np.fft.rfft2(mask) * np.conj(waves), (GRID, GRID)) / size
        # A shape that lies across the edge of the picture would come back on the other side.
        top = np.unravel_index(cover.argmax(), cover.shape)
        rows, columns = np.ogrid[:GRID, :GRID]
        near = (np.abs(rows - top[0]) <= 2) & (np.abs(columns - top[1]) <= 2)
        weight = np.where(near, np.maximum(cover - 0.9 * cover.max(), 0), 0)
        row, column = (weight * rows).sum() / weight.sum(), (weight * columns).sum() / weight.sum()
        return np.array([(column + 0.5) * STEP - REACH, REACH - (row + 0.5) * STEP]), float(cover.max())

    def find(self, photo):
        """Where the puck and the ring are. None for what is hidden."""
        seen = looks(self.flat(photo))
        nearest = ((seen[..., None, :] - self.known) ** 2).sum(-1).argmin(-1)
        found = {}
        for name, kind, pattern, high in (("puck", 1, self.puck, PUCK_HIGH), ("ring", 2, self.ring, 0.0)):
            place, share = self._place((nearest == kind).astype(np.float32), pattern)
            found[name] = place * (1 - high / CAMERA) if share > SURE else None
        return found
