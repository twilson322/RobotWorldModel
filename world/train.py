"""Learns to play: python3 -m world.train [hours]"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import table
from .agent import Agent
from .eye import NUMBERS, learn_to_see
from .model import COMMANDS, WorldModel

LENGTH = 80  # decisions in one game
BATCH, WINDOW = 48, 30  # pieces of games that are learned from at once
FIRST_GAMES, MORE_GAMES = 1000, 8
FIRST_STEPS = 3000  # with the world model alone, because practice in a wrong dream teaches nothing
STEPS_PER_GAME = 10  # training steps for each new game
MOST_GAMES = 4000
EYE_MINUTES = 6
TEST_GAMES = 100


class Album:
    """All games so far, as dots, commands and rewards."""

    def __init__(self):
        self.dots = np.zeros((MOST_GAMES, LENGTH, NUMBERS), np.float32)
        self.commands = np.zeros((MOST_GAMES, LENGTH, COMMANDS), np.float32)
        self.rewards = np.zeros((MOST_GAMES, LENGTH), np.float32)
        self.count = 0

    def add(self, dots, commands, rewards):
        new = slice(self.count, self.count + len(dots))
        self.dots[new], self.commands[new], self.rewards[new] = dots, commands, rewards
        self.count = new.stop

    def pick(self, dice):
        """Random pieces. Half of them come from the newest games."""
        newest = max(1, self.count // 4)
        games = dice.integers(0, self.count, BATCH)
        games[: BATCH // 2] = self.count - 1 - dice.integers(0, newest, BATCH // 2)
        times = dice.integers(0, LENGTH - WINDOW + 1, BATCH)[:, None] + np.arange(WINDOW)
        return [
            torch.from_numpy(kept[games[:, None], times])
            for kept in (self.dots, self.commands, self.rewards)
        ]


def wander(dice, tables, before):
    """Commands without a plan. Half of the arms swing about, and half go for the puck."""
    count = len(tables)
    commands = 0.75 * before + 0.6 * dice.normal(0, 1, (count, COMMANDS))
    behind = tables.puck + 0.05 * (tables.puck - tables.ring)
    wanted = behind - table.paddles(tables.joints)
    small = 1e-4
    sides = []
    for joint in range(COMMANDS):
        nudged = tables.joints.copy()
        nudged[:, joint] += small
        sides.append((table.paddles(nudged) - table.paddles(tables.joints)) / small)
    turns = np.stack(sides, 2)
    rates = np.linalg.solve(
        turns.transpose(0, 2, 1) @ turns + 0.02 * np.eye(COMMANDS),
        turns.transpose(0, 2, 1) @ (6 * wanted)[..., None],
    )[..., 0]
    going = rates / table.FASTEST + 0.4 * dice.normal(0, 1, (count, COMMANDS))
    half = count // 2
    commands[:half] = going[:half]
    return np.clip(commands, -1, 1)


class Dreamer:
    """Eye, world model and agent together, as one player."""

    def __init__(self, eye, model, agent):
        self.eye, self.model, self.agent, self.state = eye, model, agent, None

    def act(self, images, before, explore=False):
        dots = self.eye(torch.from_numpy(images).permute(0, 3, 1, 2).float())
        first = before is None
        self.state = (
            self.model.begin(dots)
            if first
            else self.model.see(self.state, torch.from_numpy(before), dots)
        )
        return self.agent.act(self.state, explore).numpy()


@torch.no_grad()
def play(dice, count, player=None, explore=False):
    """Whole games on the table. Without a player the arm wanders."""
    tables = table.start(dice, count)
    images = np.zeros((count, LENGTH, table.PIXELS, table.PIXELS, 3), np.uint8)
    commands = np.zeros((count, LENGTH, COMMANDS), np.float32)
    rewards = np.zeros((count, LENGTH), np.float32)
    for t in range(LENGTH):
        if t:
            tables = table.step(tables, commands[:, t])
        images[:, t], rewards[:, t] = table.draw(tables), table.rewards(tables)
        if t == LENGTH - 1:
            break
        if player:
            commands[:, t + 1] = player.act(images[:, t], commands[:, t] if t else None, explore)
        else:
            commands[:, t + 1] = wander(dice, tables, commands[:, t])
    return images, commands, rewards


def success(rewards):
    """The share of games that end with the puck in the ring."""
    return float((rewards[:, -10:].min(1) == 1).mean())


@torch.no_grad()
def dots_of(eye, images):
    return np.stack(
        [eye(torch.from_numpy(game).permute(0, 3, 1, 2).float()).numpy() for game in images]
    )


def main(hours=1.0):
    torch.manual_seed(0)
    dice = np.random.default_rng(0)
    begin = time.time()
    images, commands, rewards = play(dice, FIRST_GAMES)
    eye, painter = learn_to_see(dice, images.reshape(-1, *images.shape[2:]), EYE_MINUTES)
    album = Album()
    album.add(dots_of(eye, images), commands, rewards)
    del images

    model, agent = WorldModel(), Agent()
    dreamer = Dreamer(eye, model, agent)
    parts = {"eye": eye, "painter": painter, "model": model, "agent": agent}
    learn_model = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-5)
    learn_actor = torch.optim.AdamW(agent.actor.parameters(), 2e-4)
    learn_critic = torch.optim.AdamW(agent.critic.parameters(), 4e-4)
    step, curve = 0, []
    while (hour := (time.time() - begin) / 3600) < hours:
        left = 1 - hour / hours
        for learner, rate in ((learn_model, 1e-3), (learn_actor, 2e-4), (learn_critic, 4e-4)):
            learner.param_groups[0]["lr"] = rate * (0.1 + 0.9 * left)
        loss, losses, states = model.loss(*album.pick(dice))
        learn_model.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        learn_model.step()

        if step >= FIRST_STEPS:
            model.requires_grad_(False)
            actor_loss, critic_loss = agent.practice(model, states)
            learn_actor.zero_grad()
            learn_critic.zero_grad()
            (actor_loss + critic_loss).backward()
            torch.nn.utils.clip_grad_norm_(agent.actor.parameters(), 1.0)
            learn_actor.step()
            learn_critic.step()
            agent.follow()
            model.requires_grad_(True)
            if step % (STEPS_PER_GAME * MORE_GAMES) == 0 and album.count + MORE_GAMES <= MOST_GAMES:
                images, commands, rewards = play(dice, MORE_GAMES, dreamer, explore=True)
                album.add(dots_of(eye, images), commands, rewards)
        if step % 500 == 0:
            tested = play(np.random.default_rng(99), TEST_GAMES, dreamer)[2]
            row = {
                "hours": hour,
                "step": step,
                "games": album.count,
                "reward": float(tested.mean()),
            }
            row |= {"success": success(tested)} | {
                f"{name} loss": float(part) for name, part in losses.items()
            }
            curve.append(row)
            print("  ".join(f"{name} {value:.3g}" for name, value in row.items()), flush=True)
            save(parts, curve)
        step += 1
    save(parts, curve)


def save(parts, curve):
    torch.save({name: part.state_dict() for name, part in parts.items()}, "models/world.pt")
    Path("results/training.json").write_text(json.dumps(curve, indent=1))


if __name__ == "__main__":
    main(*(float(hours) for hours in sys.argv[1:]))
