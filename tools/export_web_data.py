"""Turns the saved studies into the project page's data and README.md.

python3 -m tools.export_web_data <page folder> <projects.json>

Train both learners, run the studies and `python3 -m pytest -q tests > results/tests.txt` first. It
stops if a result no longer supports what the page says."""

import sys
from pathlib import Path

import numpy as np
import torch

from world import table
from world.agent import DREAMS, HORIZON
from world.eye import DOTS
from world.model import MEMORY
from world.train import FIRST_STEPS, MORE_GAMES, STEPS_PER_GAME, TEST_GAMES

from .page_export import require, study, write
from .weights import load, pack

SLUG = "robot-world-model"
FILM = [1.0, 1.6, 0, 0, -0.1, 0.0, 0, 0, 0.5, 0.5]  # the table of the film strip
PLAYERS = {
    "dreamer": "Trained in the model",
    "direct": "Trained on the table only",
    "wander": "Simple rule",
}


def percent(share):
    return f"{100 * share:.0f}%"


class Results:
    def __init__(self):
        self.dreamer, self.direct, self.dreams = study("training"), study("direct"), study("dreams")
        self.games = {(row["player"], row["change"]): row for row in study("games")}

    def usual(self, player):
        return self.games[player, "As in training"]

    def miss(self, seconds):
        return self.dreams["dream"][self.dreams["seconds"].index(seconds)]


def smooth(values, width=3):
    """The mean of a few tests, because each one only has some games."""
    padded = np.pad(values, width // 2, mode="edge")
    return np.convolve(padded, np.ones(width) / width, "valid")


def learning_chart(results):
    hours = np.linspace(0, min(results.dreamer[-1]["hours"], results.direct[-1]["hours"]), 60)

    def line(curve):
        won = smooth([100 * row["success"] for row in curve])
        return np.interp(hours, [row["hours"] for row in curve], won).round(1).tolist()

    curves = [
        ("Trained in the model", results.dreamer, 1),
        ("Trained on the table only", results.direct, 2),
    ]
    return {
        "type": "line",
        "x": hours.round(3).tolist(),
        "xLabel": "Hours",
        "yLabel": "Games won, %",
        "yRange": [0, 100],
        "series": [
            {"name": name, "y": line(curve), "color": color} for name, curve, color in curves
        ],
    }


def dreams_chart(dreams):
    lines = [("Model prediction", "dream", 1), ("If the puck stayed where it was", "still", 2)]
    return {
        "type": "line",
        "x": dreams["seconds"],
        "xLabel": "Seconds without camera",
        "yLabel": "Prediction error, cm",
        "series": [{"name": name, "y": dreams[key], "color": color} for name, key, color in lines],
    }


def players_chart(results):
    rows = []
    for player, title in PLAYERS.items():
        row = results.usual(player)
        seconds = f"{row['seconds']:.1f} s" if row["seconds"] else "never"
        rows.append([title, percent(row["success"]), seconds])
    return {
        "type": "table",
        "columns": ["Player", "Games won", "Time until the ring"],
        "rows": rows,
    }


def surprises_chart(results):
    changes = dict.fromkeys(change for _, change in results.games)
    rows = [
        [c, *(percent(results.games[p, c]["success"]) for p in ("dreamer", "direct"))]
        for c in changes
    ]
    return {"type": "table", "columns": ["Games won", "With the model", "Without it"], "rows": rows}


@torch.no_grad()
def puck_error():
    """How exactly the dots tell the place of the puck, in cm."""
    eye = load()[0]
    tables = table.start(np.random.default_rng(3), 3000)
    dots = eye(torch.from_numpy(table.draw(tables)).permute(0, 3, 1, 2).float()).numpy()
    dots = np.column_stack([dots, np.ones(len(dots))])
    known, new = slice(2000), slice(2000, None)
    weights = np.linalg.lstsq(dots[known], tables.puck[known], rcond=None)[0]
    return 100 * np.median(np.linalg.norm(dots[new] @ weights - tables.puck[new], axis=1))


def numbers_for_text(results):
    dreamer, direct = (results.usual(player)["success"] for player in ("dreamer", "direct"))
    require(dreamer > direct + 0.1, "dreams do not help much any more")
    last = results.dreamer[-1]
    played = last["games"] * 80 * table.DECISION
    dreamed = (last["step"] - FIRST_STEPS) * DREAMS * HORIZON * table.DECISION
    changed = {
        c: r["success"]
        for (p, c), r in results.games.items()
        if p == "dreamer" and c != "As in training"
    }
    worst, best = min(changed, key=changed.get), max(changed, key=changed.get)
    return {
        "dreamerWins": f"{100 * dreamer:.0f}",
        "directWins": f"{100 * direct:.0f}",
        "testGames": str(results.usual("dreamer")["games"]),
        "curveGames": str(TEST_GAMES),
        "dreamedPerPlayed": f"{round(dreamed / played, -1):.0f}",
        "missOne": f"{results.miss(1.0):.0f}",
        "pixels": str(table.PIXELS),
        "pictureNumbers": f"{3 * table.PIXELS**2:,}",
        "dots": str(DOTS),
        "memory": str(MEMORY),
        "horizon": str(HORIZON),
        "starts": str(DREAMS),
        "moreGames": str(MORE_GAMES),
        "stepsPerRound": str(MORE_GAMES * STEPS_PER_GAME),
        "hours": f"{last['hours']:.0f}",
        "totalGames": f"{last['games']:,}",
        "puckError": f"{puck_error():.1f}",
        "learningVerdict": (
            f"After {last['games']:,} games, the robot trained in the model wins {percent(dreamer)} of "
            f"new games. The one trained only on the table wins {percent(direct)}."
        ),
        "dreamVerdict": (
            f"After one second the error is {results.miss(1.0):.0f} cm, and the puck is 20 cm wide. "
            f"This is the average over {results.dreams['games']} games in which the puck moved."
        ),
        "surpriseVerdict": (
            f"“{best}” hardly matters ({percent(changed[best])}). "
            f"“{worst}” is the hardest ({percent(changed[worst])})."
        ),
    }


def main(page_folder, registry_path):
    results = Results()
    charts = {
        "learning": learning_chart(results),
        "dreams": dreams_chart(results.dreams),
        "players": players_chart(results),
        "surprises": surprises_chart(results),
    }
    (Path(page_folder) / "data" / "weights.bin").write_bytes(pack(*load()).tobytes())
    write(SLUG, page_folder, registry_path, numbers_for_text(results), charts, {"film": FILM})


if __name__ == "__main__":
    require(len(sys.argv) == 3, __doc__)
    main(*sys.argv[1:])
