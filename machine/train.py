"""Teaches the finished player to play on the machine's table: python3 -m machine.train [hours]

It starts with everything that it learned on the ideal table. The state is saved every few minutes,
so a run that was stopped goes on where it was."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from machine import table
from tools.weights import load
from world.eye import learn_to_see
from world.train import MORE_GAMES, STEPS_PER_GAME, Album, Dreamer, dots_of, play, success

START = "models/world.pt"
PLAYER, STATE, CURVE = "models/machine.pt", "models/machine_state.pt", "results/machine.json"
WANDERING, PLAYED = 300, 700  # first games: without a plan, and by the player from the ideal table
EYE_MINUTES = 8
FIRST_STEPS = 1000  # with the world model alone
TEST_EVERY, TEST_GAMES = 1000, 200
RATES = {"model": 5e-4, "actor": 1e-4, "critic": 2e-4}


def first_games(dice, parts):
    ideal = Dreamer(parts["eye"], parts["model"], parts["agent"])
    images, commands, rewards = zip(
        play(dice, WANDERING), play(dice, PLAYED, ideal, explore=True), strict=True
    )
    pictures = np.concatenate(images)
    parts["eye"], parts["painter"] = learn_to_see(
        dice,
        pictures.reshape(-1, *pictures.shape[2:]),
        EYE_MINUTES,
        (parts["eye"], parts["painter"]),
        1e-3,
    )
    album = Album()
    album.add(dots_of(parts["eye"], pictures), np.concatenate(commands), np.concatenate(rewards))
    return album


def main(hours=3.0):
    table.use()
    parts = dict(zip(("eye", "painter", "model", "agent"), load(START), strict=True))
    trained = {
        "model": parts["model"],
        "actor": parts["agent"].actor,
        "critic": parts["agent"].critic,
    }
    for part in trained.values():
        part.train().requires_grad_(True)
    learners = {name: torch.optim.AdamW(part.parameters(), RATES[name]) for name, part in trained.items()}
    dice, step, spent, curve = np.random.default_rng(1), 0, 0.0, []
    torch.manual_seed(1)
    if Path(STATE).exists():
        kept = torch.load(STATE, weights_only=False)
        for name, part in parts.items():
            part.load_state_dict(kept["parts"][name])
        for name, learner in learners.items():
            learner.load_state_dict(kept["learners"][name])
        album, dice, step, spent, curve = (
            kept[k] for k in ("album", "dice", "step", "spent", "curve")
        )
    else:
        album = first_games(dice, parts)
    model, agent = parts["model"], parts["agent"]
    dreamer = Dreamer(parts["eye"], model, agent)
    begin = time.time() - 3600 * spent
    while (spent := (time.time() - begin) / 3600) < hours:
        for name, learner in learners.items():
            learner.param_groups[0]["lr"] = RATES[name] * (0.1 + 0.9 * (1 - spent / hours))
        if step % TEST_EVERY == 0:
            keep(parts, learners, album, dice, step, spent, curve, dreamer)
        loss, _, states = model.loss(*album.pick(dice))
        take_step(learners["model"], loss, model)
        if step >= FIRST_STEPS:
            model.requires_grad_(False)
            actor_loss, critic_loss = agent.practice(model, states)
            for name in ("actor", "critic"):
                learners[name].zero_grad()
            (actor_loss + critic_loss).backward()
            torch.nn.utils.clip_grad_norm_(agent.actor.parameters(), 1.0)
            learners["actor"].step()
            learners["critic"].step()
            agent.follow()
            model.requires_grad_(True)
            if step % (STEPS_PER_GAME * MORE_GAMES) == 0 and album.count + MORE_GAMES <= len(album.dots):
                images, commands, rewards = play(dice, MORE_GAMES, dreamer, explore=True)
                album.add(dots_of(parts["eye"], images), commands, rewards)
        step += 1
    keep(parts, learners, album, dice, step, spent, curve, dreamer)


def keep(parts, learners, album, dice, step, spent, curve, dreamer):
    """Tests the player and saves everything, so that a stopped run can go on from here."""
    weights = {name: part.state_dict() for name, part in parts.items()}
    state = {
        "parts": weights,
        "learners": {name: one.state_dict() for name, one in learners.items()},
        "album": album,
        "dice": dice,
        "step": step,
        "spent": spent,
        "curve": list(curve),
    }
    curve.append(test(dreamer, album, step, spent))
    torch.save(weights, PLAYER)
    torch.save(state, STATE)
    Path(CURVE).write_text(json.dumps(curve, indent=1))


def take_step(learner, loss, part):
    learner.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(part.parameters(), 1.0)
    learner.step()


def test(player, album, step, hours):
    rewards = play(np.random.default_rng(99), TEST_GAMES, player)[2]
    row = {
        "hours": hours,
        "step": step,
        "games": album.count,
        "reward": float(rewards.mean()),
        "success": success(rewards),
    }
    print("  ".join(f"{name} {value:.3g}" for name, value in row.items()), flush=True)
    return row


if __name__ == "__main__":
    main(*(float(hours) for hours in sys.argv[1:]))
