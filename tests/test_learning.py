import numpy as np
import torch

from world.agent import Agent
from world.direct import AHEAD, STACK, Direct, Player, Shelf
from world.eye import NUMBERS, Eye, Painter, redraw_loss
from world.model import MEMORY, State, WorldModel
from world.train import BATCH, WINDOW, Album, Dreamer, play


def some_games(count, seed=0):
    return play(np.random.default_rng(seed), count)


def test_a_dot_sits_on_the_only_spot():
    """With maps that are high in one place, the dot has to be exactly there."""
    eye = Eye()
    maps = torch.full((1, 16, 32, 32), -50.0)
    maps[:, :, 8, 24] = 50.0
    eye.layers = torch.nn.Module()
    eye.layers.forward = lambda _: maps
    dots = eye(torch.zeros(1, 3, 64, 64)).unflatten(-1, (16, 2))
    assert torch.allclose(dots, torch.stack([eye.axis[24], eye.axis[8]]).expand_as(dots), atol=1e-6)


def test_the_eye_learns_to_redraw():
    torch.manual_seed(0)
    pictures = torch.from_numpy(some_games(4)[0][:, ::8].reshape(-1, 64, 64, 3))
    pictures = pictures.permute(0, 3, 1, 2).float()
    eye, painter = Eye(), Painter()
    learner = torch.optim.Adam([*eye.parameters(), *painter.parameters()], 2e-3)
    losses = []
    for _ in range(40):
        loss = redraw_loss(eye, painter, pictures)
        learner.zero_grad()
        loss.backward()
        learner.step()
        losses.append(loss.item())
    assert losses[-1] < 0.3 * losses[0]


def test_model_learns_how_dots_move():
    """Dots that follow the commands are easy to learn."""
    torch.manual_seed(0)
    model, learner_steps = WorldModel(), 150
    learner = torch.optim.Adam(model.parameters(), 1e-3)
    losses = []
    for _ in range(learner_steps):
        commands = torch.rand(16, 20, 2) * 2 - 1
        places = 0.05 * commands.cumsum(1)
        dots = places.repeat(1, 1, NUMBERS // 2)
        loss, parts, _ = model.loss(dots, commands, places[..., 0])
        learner.zero_grad()
        loss.backward()
        learner.step()
        losses.append(float(parts["dots"]))
    assert np.mean(losses[-10:]) < 0.1 * np.mean(losses[:10])


def test_practice_only_changes_the_agent():
    model, agent = WorldModel().requires_grad_(False), Agent()
    states = State(torch.zeros(3, 4, MEMORY), torch.zeros(3, 4, NUMBERS))
    sum(agent.practice(model, states)).backward()
    assert all(p.grad is None for p in model.parameters())
    assert any(p.grad.abs().sum() > 0 for p in agent.actor.parameters())
    assert all(p.grad is None for p in agent.slow_critic.parameters())


def test_pieces_of_games_belong_together():
    album = Album()
    count, length = 6, album.rewards.shape[1]
    numbered = np.arange(count * length, dtype=np.float32).reshape(count, length)
    album.add(
        np.repeat(numbered[..., None], NUMBERS, 2), np.repeat(numbered[..., None], 2, 2), numbered
    )
    dots, commands, rewards = album.pick(np.random.default_rng(1))
    assert dots.shape[:2] == commands.shape[:2] == rewards.shape == (BATCH, WINDOW)
    assert (dots[..., 0] == rewards).all() and (commands[..., 1] == rewards).all()
    assert (rewards.diff(dim=1) == 1).all()


def test_both_learners_play(tmp_path):
    images, commands, rewards = some_games(4)
    dreamer = Dreamer(Eye(), WorldModel(), Agent())
    for player in (dreamer, Player(Direct())):
        assert play(np.random.default_rng(0), 2, player, explore=True)[2].shape == (2, 80)
    shelf = Shelf(tmp_path, 10)
    shelf.add(images, commands, rewards)
    pictures, chosen, summed, later = shelf.pick(np.random.default_rng(0))
    assert pictures.shape == later.shape and pictures.shape[1] == 3 * STACK
    assert len(chosen) == len(summed) and summed.max() <= AHEAD


def test_painter_draws_a_picture():
    assert Painter()(torch.zeros(2, NUMBERS)).shape == (2, 3, 64, 64)
