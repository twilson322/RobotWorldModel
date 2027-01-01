"""Talks with the board that moves the arm, over USB."""

import re
import time

FASTEST = (1.4, 1.9)  # rad/s for a command of 1
WAIT = 0.05  # s


class Board:
    def __init__(self, port="/dev/ttyACM0"):
        import serial

        self.port = serial.Serial(port, timeout=WAIT, write_timeout=WAIT)

    def say(self, text):
        self.port.write((text + "\r").encode())

    def hold(self):
        """Takes hold of the arm. Says why when the board refuses."""
        self.port.reset_input_buffer()
        self.say("g")
        answer = self.answer(r"holds the arm|not now|first set.*")
        if answer is None or answer[0] != "holds the arm":
            raise SystemExit(f"The board does not hold the arm: {answer[0] if answer else 'no answer'}")

    def rest(self):
        self.say("l")

    def move(self, command):
        """command: from -1 to 1 for the shoulder and the elbow. The board stops by itself when none comes for 0.3 s."""
        self.say("v " + " ".join(str(round(1000 * fastest * float(c))) for fastest, c in zip(FASTEST, command, strict=True)))

    def angles(self):
        """The angles of the shoulder and the elbow in radians."""
        self.say("p")
        answer = self.answer(r"j (-?\d+) (-?\d+)")
        if answer is None:
            raise SystemExit("The board does not answer.")
        return int(answer[1]) / 1000, int(answer[2]) / 1000

    def answer(self, pattern):
        until = time.monotonic() + 4 * WAIT
        while time.monotonic() < until:
            line = self.port.readline().decode(errors="replace").strip()
            if line.startswith("fault"):
                raise SystemExit(f"The board stopped: {line}")
            if found := re.fullmatch(pattern, line):
                return found
        return None
