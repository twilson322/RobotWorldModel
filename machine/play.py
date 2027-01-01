"""Plays on the machine: python3 -m machine.play

Before that: python3 -m machine.set_up"""

import time

from machine.board import Board
from machine.camera import Camera
from machine.game import Game
from machine.view import View

from world.table import DECISION

LATE, WIN_TURNS = 0.03, 10


def main():
    game, camera, board = Game(View.load()), Camera(), Board()
    board.hold()
    command, won, begin = (0.0, 0.0), 0, time.monotonic()
    try:
        while won < WIN_TURNS:
            board.move(command)
            angles, photo = board.angles(), camera.photo()
            command = game.turn(photo, angles)
            won = won + 1 if game.won() else 0
            begin += DECISION
            left = begin - time.monotonic()
            if left < -LATE:
                print(f"a turn took {1000 * (DECISION - left):.0f} ms")
                begin = time.monotonic()
            time.sleep(max(0.0, left))
        print("The puck is in the ring.")
    finally:
        board.move((0.0, 0.0))
        time.sleep(0.5)
        board.rest()


if __name__ == "__main__":
    main()
