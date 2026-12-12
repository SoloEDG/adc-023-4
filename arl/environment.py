"""Partially observed two-state stochastic process, no graphics."""
import random

class Process:
    def __init__(self, seed, horizon=13, state_flip_probability=0.18,
                 termination_probability=0.035, observation_accuracy=0.8):
        if not 0.0 <= state_flip_probability <= 1.0:
            raise ValueError('invalid state flip probability')
        if not 0.0 <= termination_probability <= 1.0:
            raise ValueError('invalid termination probability')
        if not 0.0 <= observation_accuracy <= 1.0:
            raise ValueError('invalid observation accuracy')
        self.rng = random.Random(seed)
        self.horizon = horizon
        self.state_flip_probability = state_flip_probability
        self.termination_probability = termination_probability
        self.observation_accuracy = observation_accuracy
        self.clock = 0
        self.state = self.rng.choice((-1, 1))

    def observe(self):
        return self.state if self.rng.random() < self.observation_accuracy else -self.state

    def reset(self):
        self.clock = 0
        self.state = self.rng.choice((-1, 1))
        return self.observe()

    def step(self, action):
        reward = 1.0 if action == int(self.state > 0) else -0.25
        if self.rng.random() < self.state_flip_probability:
            self.state *= -1
        self.clock += 1
        terminal = self.rng.random() < self.termination_probability
        truncated = self.clock == self.horizon and not terminal
        return self.observe(), reward, terminal, truncated
