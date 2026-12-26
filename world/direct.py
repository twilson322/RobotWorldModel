"""Learning without a world model, for comparison: python3 -m world.direct

It learns directly from pictures to commands. It gets the same number of games at the same moments
and the same time as the dreamer, which has to be trained first. The method follows DrQ-v2 (Yarats
and others): two critics, targets a few decisions ahead, and pictures that are shifted a little."""

import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import table
from .agent import FUTURE
from .eye import even_light
from .model import COMMANDS, HIDDEN, layers
from .train import FIRST_GAMES, LENGTH, MORE_GAMES, TEST_GAMES, play, success

STACK = 3  # pictures that are seen at once, so that speeds are visible
AHEAD = 3  # decisions until the critic takes over
BATCH = 192
SHIFT = 3  # pixels
CARE = 0.2  # how much the noise of the wanted command may be
CHANNELS = (24, 32, 48, 64)
SEEN = CHANNELS[-1] * (table.PIXELS // 16) ** 2
FEATURES = 64
CHECKPOINT = Path("build/direct.pt")  # an interrupted training continues from here
CALM_AFTER = 0.5  # the share of the training after which it only explores a little


class Direct(nn.Module):
    def __init__(self):
        super().__init__()
        shrink = []
        for inputs, outputs in zip((3 * STACK, *CHANNELS), CHANNELS, strict=False):
            shrink += [nn.Conv2d(inputs, outputs, 4, 2, 1), nn.GroupNorm(1, outputs), nn.SiLU()]
        self.shrink = nn.Sequential(*shrink, nn.Flatten())
        self.actor = layers(SEEN, FEATURES, HIDDEN, HIDDEN, COMMANDS)
        self.critics = nn.ModuleList(layers(SEEN + COMMANDS, HIDDEN, HIDDEN, 1) for _ in range(2))
        self.slow_critics = copy.deepcopy(self.critics).requires_grad_(False)

    def look(self, pictures):
        pictures = even_light(pictures.unflatten(1, (STACK, 3))).flatten(1, 2)
        return self.shrink((pictures / 255.0 - 0.5).contiguous(memory_format=torch.channels_last))

    def values(self, critics, seen, command):
        return torch.stack([critic(torch.cat([seen, command], -1))[..., 0] for critic in critics])

    def choose(self, seen, noise=0.0):
        return (torch.tanh(self.actor(seen)) + noise).clamp(-1, 1)


class Player:
    """Plays whole games with the last pictures in mind."""

    def __init__(self, learner):
        self.learner, self.noise, self.pictures = learner, 1.0, None

    def act(self, images, before, explore=False):
        new = torch.from_numpy(images).permute(0, 3, 1, 2).float()
        self.pictures = [new] * STACK if before is None else [*self.pictures[1:], new]
        noise = self.noise * torch.randn(len(images), COMMANDS) if explore else 0.0
        return self.learner.choose(self.learner.look(torch.cat(self.pictures, 1)), noise).numpy()


class Shelf:
    """All games so far, as pictures. They are kept in files, because they are too large for the
    memory."""

    def __init__(self, folder, games, count=0):
        def file(name, size, kind):
            path = Path(folder) / f"{name}.npy"
            path.parent.mkdir(parents=True, exist_ok=True)
            shape = (games, LENGTH, *size)
            return np.lib.format.open_memmap(path, "r+" if count else "w+", kind, shape)

        self.images = file("images", (table.PIXELS, table.PIXELS, 3), np.uint8)
        self.commands = file("commands", (COMMANDS,), np.float32)
        self.rewards = file("rewards", (), np.float32)
        self.count = count

    def add(self, *game_parts):
        new = slice(self.count, self.count + len(game_parts[0]))
        for kept, part in zip((self.images, self.commands, self.rewards), game_parts, strict=True):
            kept[new] = part
        self.count = new.stop

    def pick(self, dice):
        games = dice.integers(0, self.count, BATCH)
        times = dice.integers(STACK - 1, LENGTH - AHEAD, BATCH)

        def stack(last):
            steps = last[:, None] + np.arange(1 - STACK, 1)
            pictures = torch.from_numpy(self.images[games[:, None], steps]).permute(0, 1, 4, 2, 3)
            return shifted(pictures.flatten(1, 2).float())

        # The command at t + 1 is the answer to the picture at t.
        commands = torch.from_numpy(self.commands[games, times + 1])
        later = self.rewards[games[:, None], times[:, None] + 1 + np.arange(AHEAD)]
        rewards = torch.from_numpy((later * FUTURE ** np.arange(AHEAD)).sum(1).astype(np.float32))
        return stack(times), commands, rewards, stack(times + AHEAD)


def shifted(pictures):
    """Moves each stack by a few pixels, so that the learner can not memorize it."""
    size = table.PIXELS
    padded = F.pad(pictures, [SHIFT] * 4, mode="replicate")
    corners = torch.randint(0, 2 * SHIFT + 1, (len(pictures), 2)).tolist()
    return torch.stack(
        [p[:, y : y + size, x : x + size] for p, (y, x) in zip(padded, corners, strict=True)]
    )


def learn(learner, learn_critic, learn_actor, batch, noise):
    pictures, commands, rewards, next_pictures = batch
    seen = learner.look(pictures)
    with torch.no_grad():
        next_seen = learner.look(next_pictures)
        care = (noise * torch.randn(BATCH, COMMANDS)).clamp(-CARE, CARE)
        best = (
            learner.values(learner.slow_critics, next_seen, learner.choose(next_seen, care))
            .min(0)
            .values
        )
        target = rewards + FUTURE**AHEAD * best
    loss = ((learner.values(learner.critics, seen, commands) - target) ** 2).mean()
    learn_critic.zero_grad()
    loss.backward()
    learn_critic.step()

    seen = seen.detach()
    loss = -learner.values(learner.critics, seen, learner.choose(seen)).min(0).values.mean()
    learn_actor.zero_grad()
    loss.backward()
    learn_actor.step()
    with torch.no_grad():
        for slow, fast in zip(
            learner.slow_critics.parameters(), learner.critics.parameters(), strict=True
        ):
            slow.lerp_(fast, 0.01)


def main():
    torch.manual_seed(0)
    dice = np.random.default_rng(0)
    dreamer = json.loads(Path("results/training.json").read_text())
    hours, games = ([row[name] for row in dreamer] for name in ("hours", "games"))
    begin = time.time()
    learner, saved = Direct(), None
    if CHECKPOINT.exists():
        saved = torch.load(CHECKPOINT, weights_only=False)
    shelf = Shelf("build/direct", games[-1], saved["count"] if saved else 0)
    player = Player(learner)
    learn_critic = torch.optim.Adam(
        [*learner.shrink.parameters(), *learner.critics.parameters()], 3e-4
    )
    learn_actor = torch.optim.Adam(learner.actor.parameters(), 3e-4)
    parts = {"learner": learner, "learn_critic": learn_critic, "learn_actor": learn_actor}
    step, curve = 0, []
    if saved:
        for name, part in parts.items():
            part.load_state_dict(saved[name])
        begin, step, curve = begin - saved["seconds"], saved["step"], saved["curve"]
    else:
        shelf.add(*play(dice, FIRST_GAMES))
    while (hour := (time.time() - begin) / 3600) < hours[-1]:
        player.noise = max(0.1, 1 - 0.9 * hour / hours[-1] / CALM_AFTER)
        learn(learner, learn_critic, learn_actor, shelf.pick(dice), player.noise)
        step += 1
        if shelf.count + MORE_GAMES <= np.interp(hour, hours, games):
            shelf.add(*play(dice, MORE_GAMES, player, explore=True))
        if hour > len(curve) * hours[-1] / 40:
            rewards = play(np.random.default_rng(99), TEST_GAMES, player)[2]
            row = {"hours": hour, "step": step, "games": shelf.count}
            curve.append(row | {"reward": float(rewards.mean()), "success": success(rewards)})
            print("  ".join(f"{name} {value:.3g}" for name, value in curve[-1].items()), flush=True)
            Path("results/direct.json").write_text(json.dumps(curve, indent=1))
            torch.save(learner.state_dict(), "models/direct.pt")
            state = {name: part.state_dict() for name, part in parts.items()}
            state |= {"count": shelf.count, "seconds": time.time() - begin, "step": step}
            torch.save(state | {"curve": curve}, CHECKPOINT)
    CHECKPOINT.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
