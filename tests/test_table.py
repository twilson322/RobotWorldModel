import numpy as np
import pytest

from world import table
from world.train import play, success


@pytest.fixture
def tables():
    return table.start(np.random.default_rng(0), 200)


def test_nothing_leaves_the_table(tables):
    dice = np.random.default_rng(1)
    for _ in range(100):
        tables = table.step(tables, dice.uniform(-1, 1, (200, 2)))
        assert np.abs(tables.puck).max() <= table.EDGE - table.PUCK + 1e-9
        assert (table.ELBOW[0] <= tables.joints[:, 1]).all() and (
            tables.joints[:, 1] <= table.ELBOW[1]
        ).all()


def test_puck_never_ends_inside_the_paddle(tables):
    dice = np.random.default_rng(2)
    for _ in range(60):
        tables = table.step(tables, dice.uniform(-1, 1, (200, 2)))
        apart = np.linalg.norm(tables.puck - table.paddles(tables.joints), axis=1)
        squeezed = (np.abs(tables.puck) > table.EDGE - table.PUCK - 1e-6).any(
            1
        )  # between the paddle and a wall
        assert apart[~squeezed].min() > table.PADDLE + table.PUCK - 1e-6


def test_a_free_puck_slows_down_as_calculated():
    """dv/dt = -(friction + drag v) has the solution v = (v0 + f/d) exp(-d t) - f/d."""
    tables = table.start(np.random.default_rng(3), 1)
    tables.joints[:] = [[0.2, 2.6]]
    tables.puck[:], tables.speed[:] = [[-0.6, 0.5]], [[0.9, 0.0]]
    for _ in range(8):
        tables = table.step(tables, np.zeros((1, 2)))
    ratio = table.FRICTION / table.DRAG
    wanted = (0.9 + ratio) * np.exp(-table.DRAG * 0.8) - ratio
    assert tables.speed[0, 0] == pytest.approx(wanted, abs=2e-3)


def test_paddle_speed_is_the_change_of_its_place(tables):
    rates, small = np.random.default_rng(4).uniform(-2, 2, (200, 2)), 1e-6
    ahead, behind = (table.paddles(tables.joints + sign * small * rates) for sign in (1, -1))
    assert np.allclose(
        table.paddle_speeds(tables.joints, rates), (ahead - behind) / (2 * small), atol=1e-6
    )


def test_the_camera_sees_everything(tables):
    images = table.draw(tables).astype(int)
    images = images[
        (np.abs(table.paddles(tables.joints)) < table.EDGE).all(1)
    ]  # the arm can reach over the edge
    for name in ("ring", "puck", "arm", "paddle"):
        close = np.abs(images - np.array(table.COLORS[name])).sum(-1) < 40
        assert (close.sum((1, 2)) > 3).mean() > 0.95, name


def test_same_dice_give_the_same_games():
    ones, others = (play(np.random.default_rng(5), 4) for _ in range(2))
    assert all(np.array_equal(a, b) for a, b in zip(ones, others, strict=True))


def test_only_games_that_end_in_the_ring_count():
    rewards = np.full((3, 80), 0.1)
    rewards[0, 60:] = 1
    rewards[1, 20:70] = 1
    assert success(rewards) == pytest.approx(1 / 3)
