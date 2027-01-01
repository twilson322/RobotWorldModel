"""Shows a photo and asks where the table and its colors are: python3 -m machine.set_up

It needs a screen. Click the four inner corners of the table as the arm sees them: far left, far right, near right, near left. Then
click the bare table, the puck and the ring."""

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from machine.camera import Camera
from machine.view import View

NEAR = 4  # points around a click


def main():
    camera = Camera()
    time.sleep(2)  # until the brightness has settled
    photo = camera.photo()
    plt.imshow(photo)
    plt.title("Corners: far left, far right, near right, near left. Then table, puck, ring.")
    clicks = plt.ginput(7, timeout=0)
    color = lambda x, y: np.median(photo[int(y) - NEAR : int(y) + NEAR + 1, int(x) - NEAR : int(x) + NEAR + 1], (0, 1)).tolist()  # noqa: E731
    setting = {"corners": clicks[:4], "colors": {name: color(*spot) for name, spot in zip(("table", "puck", "ring"), clicks[4:], strict=True)}}
    found = View(**setting).find(photo)
    if found["puck"] is None or found["ring"] is None:
        raise SystemExit("I cannot find the puck and the ring with these clicks. Try again with more light.")
    Path("view.json").write_text(json.dumps(setting))
    print("puck at", (500 * found["puck"]).round(), "mm, ring at", (500 * found["ring"]).round(), "mm from the middle. Saved.")


if __name__ == "__main__":
    main()
