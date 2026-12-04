"""Run a seeded native Aidge PPO training smoke test on Pendulum."""

import gymnasium as gym

from aidge_rl import Agent, Trainer
from aidge_rl.algorithms.ppo import PPO, PPOConfig


def main():
    """Train through AidgeRL's public API and print the final update diagnostics."""
    env = gym.make("Pendulum-v1")
    try:
        agent = Agent(
            PPO, observation_space=env.observation_space, action_space=env.action_space,
            config=PPOConfig(rollout_steps=256, minibatch_size=64), seed=7,
        )
        print(Trainer(agent, env).train(4096, seed=7))
        print(agent.last_metrics)
    finally:
        env.close()


if __name__ == "__main__":
    main()
