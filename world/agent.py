"""The part that acts. It only ever practices in dreams of the world model."""

import copy

import torch
from torch import nn
from torch.distributions import Independent, Normal
from torch.nn import functional as F

from .eye import NUMBERS
from .model import COMMANDS, HIDDEN, MEMORY, State, layers

HORIZON = 15  # decisions that are imagined at a time
FUTURE = 0.97  # how much one decision later counts
TRUST = 0.95  # how far the dream is believed before the critic takes over
CURIOSITY = 3e-4
DREAMS = 256  # at once


class Agent(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = layers(MEMORY + NUMBERS, HIDDEN, HIDDEN, 2 * COMMANDS)
        self.critic = layers(MEMORY + NUMBERS, HIDDEN, HIDDEN, 1)
        self.slow_critic = copy.deepcopy(self.critic).requires_grad_(False)

    def choices(self, state):
        middle, spread = self.actor(state.joined()).chunk(2, -1)
        return Independent(Normal(torch.tanh(middle), 0.05 + 0.95 * torch.sigmoid(spread)), 1)

    def act(self, state, explore=False):
        choices = self.choices(state)
        return (choices.sample() if explore else choices.mean).clamp(-1, 1)

    def practice(self, model, states):
        """Dreams from many moments at once and judges what happened. Gives the losses of the actor
        and the critic."""
        flat = [part.detach().flatten(0, 1) for part in states]
        chosen = torch.randint(0, len(flat[0]), (DREAMS,))
        state = State(*(part[chosen] for part in flat))
        joined, spreads = [state.joined()], []
        for _ in range(HORIZON):
            choices = self.choices(state)
            state = model.dream(state, choices.rsample().clamp(-1, 1))
            joined.append(state.joined())
            spreads.append(choices.entropy())
        joined = torch.stack(joined)
        rewards = model.reward(joined[1:, :, MEMORY:])[..., 0]
        values = self.slow_critic(joined[1:])[..., 0]
        returns, following = [], values[-1]
        for reward, value in zip(rewards.flip(0), values.flip(0), strict=True):
            following = reward + FUTURE * ((1 - TRUST) * value + TRUST * following)
            returns.append(following)
        returns = torch.stack(returns[::-1])
        discount = FUTURE ** torch.arange(HORIZON)[:, None]
        actor_loss = -(discount * (returns + CURIOSITY * torch.stack(spreads))).mean()
        critic_loss = F.mse_loss(self.critic(joined[:-1].detach())[..., 0], returns.detach())
        return actor_loss, critic_loss

    def follow(self, share=0.02):
        """The slow critic moves toward the fast one."""
        with torch.no_grad():
            for slow, fast in zip(
                self.slow_critic.parameters(), self.critic.parameters(), strict=True
            ):
                slow.lerp_(fast, share)
