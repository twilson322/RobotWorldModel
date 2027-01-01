# Robot World Model

A two-joint robot arm learns to push a puck into a ring from 64 x 64 camera pictures, on two CPU cores. It learns to see, learns how its world moves, and then practices in imagination.

Project page, where you can steer the dream or play against the robot: https://whoistristanwilson.com/robot-world-model/

## Results

- Wins 81% of 500 new games. A model-free learner (DrQ-v2 style) with the same games and the same time wins 3%.
- Trained in 2 hours on two CPU cores with 3,704 games of 8 s, and imagined about 350 s for each second of play.
- The dots locate the puck within 0.4 cm (median), without any labels.
- With closed eyes, the predicted puck is off by 4 cm after 1 s (median over games in which it moves).

## How It Works

1. **Eye and painter** (`world/eye.py`): a small convolutional network places 16 keypoints with a spatial softmax. A second one has to redraw the picture from Gaussian blobs at these keypoints (Jakab et al., 2018). Pixels that differ from the table count ten times as much.
2. **World model** (`world/model.py`): a GRU with 256 units and small MLPs predict the keypoints after each command, and the reward. It is trained on short open-loop rollouts from random moments.
3. **Agent** (`world/agent.py`): actor and critic are trained on imagined rollouts of 15 decisions, with gradients through the world model and lambda returns, as in Dreamer.
4. **Player** (`src/`): the table and all networks again in C++20 without libraries, for the browser. Tests compare it with the Python code.

The first design was a categorical RSSM that reconstructed whole pictures. On this hardware it stayed too blurry to place the puck, and its reward predictions did not correlate with the reward.

## The Machine

The folder `machine/` holds everything for an arm of half the size that plays on a table of 1 x 1 m. Its CAD, boards and firmware are on the project page.

- `table.py`: the same game without air below the puck, with a taller arm, a camera that is aimed badly, and changing friction and light. Each command takes effect one decision later.
- `train.py`: teaches the finished player this table. After 2.3 hours it wins 77% of 1,500 new games.
- `view.py`, `camera.py`, `board.py`, `game.py`, `play.py`, `set_up.py`: the program of the small computer. It finds the table in a photo, redraws it the way the networks know it, and sends joint speeds to the board.
- `test_player.py`: plays with drawn photos that have shadows, noise and uneven light. The player wins 18 of 24 games.

## Limits

- The world is a small 2D simulation, seen from straight above.
- Each learner was trained with one seed.
- The keypoints need a fixed camera and a plain background.

## Running It

It needs CMake and a C++20 compiler for the player.

```
pip install -r requirements.txt
cmake -B build && cmake --build build
python3 -m pytest tests
python3 -m world.train 2
python3 -m world.direct
python3 -m study.games
python3 -m study.dreams
python3 -m machine.train 2.3
python3 -m machine.test_player
```
