# Robot World Model

A two-joint robot arm learns to push a puck into a ring from {pixels} x {pixels} camera pictures, on two CPU cores. It learns to see, learns how its world moves, and then practices in imagination.

Project page, where you can steer the dream or play against the robot: {siteUrl}

## Results

- Wins {dreamerWins}% of {testGames} new games. A model-free learner (DrQ-v2 style) with the same games and the same time wins {directWins}%.
- Trained in {hours} hours on two CPU cores with {totalGames} games of 8 s, and imagined about {dreamedPerPlayed} s for each second of play.
- The dots locate the puck within {puckError} cm (median), without any labels.
- With closed eyes, the predicted puck is off by {missOne} cm after 1 s (median over games in which it moves).

## How It Works

1. **Eye and painter** (`world/eye.py`): a small convolutional network places {dots} keypoints with a spatial softmax. A second one has to redraw the picture from Gaussian blobs at these keypoints (Jakab et al., 2018). Pixels that differ from the table count ten times as much.
2. **World model** (`world/model.py`): a GRU with {memory} units and small MLPs predict the keypoints after each command, and the reward. It is trained on short open-loop rollouts from random moments.
3. **Agent** (`world/agent.py`): actor and critic are trained on imagined rollouts of {horizon} decisions, with gradients through the world model and lambda returns, as in Dreamer.
4. **Player** (`src/`): the table and all networks again in C++20 without libraries, for the browser. Tests compare it with the Python code.

The first design was a categorical RSSM that reconstructed whole pictures. On this hardware it stayed too blurry to place the puck, and its reward predictions did not correlate with the reward.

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
```
