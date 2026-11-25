import numpy as np

class ToyResourceEnv:
    """Small discretised teaching environment for power split decisions.

    State is a quantised load class (0,1,2); action is a power-bias choice.
    This is a pedagogical Q-learning example, not a validated wireless policy.
    """
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.state = 1

    def reset(self):
        self.state = int(self.rng.integers(0, 3))
        return self.state

    def step(self, action):
        if action not in (0, 1, 2):
            raise ValueError("action must be 0, 1 or 2")
        # Reward favours higher resource for high load, lower for low load.
        mismatch = abs(action-self.state)
        reward = 1.0 - 0.6*mismatch - 0.15*(action == 2 and self.state == 0)
        self.state = int(np.clip(self.state + self.rng.choice([-1, 0, 1]), 0, 2))
        return self.state, float(reward), False, {}

def train_q_learning(episodes=1500, steps_per_episode=20, alpha=0.15,
                     gamma=0.9, epsilon=0.15, seed=0):
    env = ToyResourceEnv(seed)
    q = np.zeros((3, 3), dtype=float)
    rng = np.random.default_rng(seed+1)
    returns = []
    for _ in range(episodes):
        state = env.reset()
        total = 0.0
        for _ in range(steps_per_episode):
            action = int(rng.integers(3)) if rng.random() < epsilon else int(np.argmax(q[state]))
            next_state, reward, _, _ = env.step(action)
            q[state, action] += alpha*(reward + gamma*np.max(q[next_state]) - q[state, action])
            state = next_state
            total += reward
        returns.append(total)
    return q, np.asarray(returns)
