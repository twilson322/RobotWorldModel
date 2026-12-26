"""The C++ player has to do the same as the Python code that the agent was trained with."""

from ctypes import c_double

import numpy as np
import pytest
import torch

from tools.weights import pack
from world import table
from world.agent import Agent
from world.eye import NUMBERS, Eye, Painter
from world.model import COMMANDS, WorldModel
from world.player import Play


@pytest.fixture(scope="module")
def minds():
    torch.manual_seed(3)
    parts = [part.eval() for part in (Eye(), Painter(), WorldModel(), Agent())]
    return parts, Play(pack(*parts))


def numbers_of(tables, k):
    parts = (tables.joints, tables.rates, tables.puck, tables.speed, tables.ring)
    return np.concatenate([part[k] for part in parts])


def test_same_table_and_same_picture(minds):
    play, dice = minds[1], np.random.default_rng(0)
    tables = table.start(dice, 40)
    for k in range(len(tables)):
        play.table = numbers_of(tables, k)
        one = table.Tables(
            *(
                getattr(tables, name)[k : k + 1]
                for name in ("joints", "rates", "puck", "speed", "ring")
            )
        )
        for _ in range(30):
            command = dice.uniform(-1, 1, COMMANDS).astype(np.float32)
            one = table.step(one, command[None])
            play.world_step(command)
        assert np.allclose(play.table, numbers_of(one, 0), atol=1e-6)
        assert np.abs(play.picture().astype(int) - table.draw(one)[0]).max() <= 1
        assert play.world_reward() == pytest.approx(table.rewards(one)[0], abs=1e-5)


@torch.no_grad()
def test_the_eye_sees_the_same_in_every_light(minds):
    (eye, *_), play = minds
    bright = table.draw(table.start(np.random.default_rng(2), 1))
    dots = []
    for light in ([1, 1, 1], [0.6, 0.6, 0.6], [1, 0.8, 0.5]):
        picture = (bright * np.array(light)).astype(np.uint8)
        play.mind_begin(picture[0].copy())
        found = np.empty(NUMBERS, np.float32)
        play.mind_dots(found)
        dots.append(eye(torch.from_numpy(picture).permute(0, 3, 1, 2).float())[0].numpy())
        assert np.allclose(found, dots[-1], atol=1e-4)
    assert np.abs(np.diff(dots, axis=0)).max() < 0.02


@torch.no_grad()
def test_same_mind(minds):
    (eye, painter, model, agent), play = minds
    dice = np.random.default_rng(1)
    tables = table.start(dice, 1)

    def look():
        picture = table.draw(tables)
        return picture[0].copy(), eye(torch.from_numpy(picture).permute(0, 3, 1, 2).float())

    picture, dots = look()
    state = model.begin(dots)
    play.mind_begin(picture)
    for t in range(12):
        command = dice.uniform(-1, 1, (1, COMMANDS)).astype(np.float32)
        tables = table.step(tables, command)
        picture, dots = look()
        given = torch.from_numpy(command)
        if t % 3:
            state = model.see(state, given, dots)
            play.mind_see(command[0], picture)
        else:
            state = model.dream(state, given)
            play.mind_dream(command[0])
    dots, acted = np.empty(NUMBERS, np.float32), np.empty(COMMANDS, np.float32)
    play.mind_dots(dots)
    assert np.allclose(dots, state.dots[0], atol=2e-3)
    wanted = np.clip(painter(state.dots)[0].permute(1, 2, 0).numpy(), 0, 255)
    assert np.abs(play.picture("mind_paint") - wanted).max() < 3
    play.mind_act(acted)
    assert np.allclose(acted, agent.act(state)[0], atol=5e-3)
    assert play.mind_reward() == pytest.approx(float(model.reward(state.dots)), abs=5e-3)


def test_wrong_weights_are_refused(minds):
    weights = pack(*minds[0])
    for wrong in (weights[:-1], np.append(weights, np.float16(0)), weights[:0]):
        with pytest.raises(ValueError):
            Play(wrong)


def test_the_hand_goes_where_it_should(minds):
    play = minds[1]
    play.table = [1.2, 1.4, 0, 0, 0.8, 0.8, 0, 0, -0.8, 0.8]
    for place in ([0.3, 0.1], [-0.4, -0.3], [0.0, 0.35]):
        for _ in range(60):
            command = np.empty(COMMANDS, np.float32)
            play.world_reach(*(c_double(v) for v in place), command)
            play.world_step(command)
        assert np.linalg.norm(table.paddles(play.table[None, :2])[0] - place) < 0.03
