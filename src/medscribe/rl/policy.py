
import random

from medscribe.rl.environment import ACTIONS


class QLearningPolicy:
    def __init__(
        self,
        learning_rate=0.1,
        discount_factor=0.9,
        epsilon=1.0,
        epsilon_decay=0.995,
        min_epsilon=0.05,
        seed=42,
    ):
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon

        self.rng = random.Random(seed)
        self.q_table = {}

    def _get_values(self, state):
        if state not in self.q_table:
            self.q_table[state] = {action: 0.0 for action in ACTIONS}

        return self.q_table[state]

    def choose_action(self, state, training=True):
        values = self._get_values(state)

        if training and self.rng.random() < self.epsilon:
            return self.rng.choice(ACTIONS)

        best_value = max(values.values())
        best_actions = [
            action for action, value in values.items()
            if value == best_value
        ]

        return self.rng.choice(best_actions)

    def update(self, state, action, reward, next_state, done):
        current_values = self._get_values(state)
        current_q = current_values[action]

        if done or next_state is None:
            target = reward
        else:
            next_values = self._get_values(next_state)
            target = reward + self.discount_factor * max(
                next_values.values()
            )

        current_values[action] = current_q + self.learning_rate * (
            target - current_q
        )

    def decay_epsilon(self):
        self.epsilon = max(
            self.min_epsilon,
            self.epsilon * self.epsilon_decay,
        )
