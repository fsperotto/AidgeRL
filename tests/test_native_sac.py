"""Native SAC objective gradients and training lifecycle."""
import importlib.util
import unittest

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_NATIVE = all(importlib.util.find_spec(m) is not None for m in
                 ("aidge_core", "aidge_learning", "aidge_backend_cpu", "gymnasium"))


@unittest.skipUnless(HAS_NUMPY, "requires NumPy")
class SACMathTests(unittest.TestCase):
    def test_reparameterized_gradient_with_asymmetric_action_bounds(self):
        """Verify the score and tanh chain rule for a non-unit action scale."""
        import numpy as np
        from aidge_rl.algorithms.sac import _policy_gradient, _sample_policy

        output = np.array([[0.4, -0.2], [0.3, 0.1]], dtype=float)
        scale, bias = np.array([2.5]), np.array([0.6])
        noise = np.array([[0.3], [-1.1]])
        q_gradient = np.array([[1.2], [-0.8]])
        alpha = 0.2

        def objective(raw):
            action, logp, *_ = _sample_policy(raw, scale, bias, noise)
            return np.mean(alpha * logp - q_gradient * action)

        _, _, unit, std, squashed = _sample_policy(output, scale, bias, noise)
        analytic = _policy_gradient(unit, std, squashed, noise, q_gradient, scale, alpha)
        numeric = np.empty_like(output)
        for position in np.ndindex(output.shape):
            delta = np.zeros_like(output)
            delta[position] = 1e-3
            numeric[position] = (objective(output + delta) - objective(output - delta)) / 2e-3
        np.testing.assert_allclose(analytic, numeric, atol=3e-5)


@unittest.skipUnless(HAS_NATIVE, "requires native SAC dependencies")
class SACTrainingTests(unittest.TestCase):
    def test_training_replay_and_time_limits(self):
        """Exercise training, target updates, replay wraparound and deterministic actions."""
        import gymnasium as gym
        import numpy as np
        from aidge_rl import Agent, Trainer
        from aidge_rl.algorithms.sac import SAC, SACConfig

        cfg = SACConfig(buffer_size=12, batch_size=4, learning_starts=4, hidden_size=8)
        with gym.make("Pendulum-v1", max_episode_steps=3) as env:
            obs, _ = env.reset(seed=19)
            agent = Agent(SAC, observation_space=env.observation_space,
                          action_space=env.action_space, config=cfg, seed=7)
            sac = agent.implementation
            before = agent.act(obs, deterministic=True)
            for target, critic in zip(sac._targets, sac._critics):
                for dst, src in zip(target.parameters, critic.parameters):
                    np.testing.assert_array_equal(np.asarray(dst), np.asarray(src))
            trainer = Trainer(agent, env)
            trainer.train(9, seed=7)
            trainer.train(9, seed=8)
            self.assertEqual(sac._steps, 18)
            self.assertEqual(sac._updated_at, 18)
            self.assertIsNone(sac.learn())
            np.testing.assert_array_equal(sac._replay[-1], 0)  # Only truncations.
            after = agent.act(obs, deterministic=True)
            self.assertTrue(env.action_space.contains(after))
            self.assertFalse(np.array_equal(before, after))
            np.testing.assert_array_equal(after, agent.act(obs, deterministic=True))
