"""Numerical and scheduler tests for the optional native PPO learner."""

import importlib.util
import unittest

from aidge_rl import Agent, Trainer

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_AIDGE = all(importlib.util.find_spec(m) is not None for m in (
    "aidge_core", "aidge_backend_cpu", "aidge_learning", "aidge_backend_python_bridge",
))
HAS_GYM = importlib.util.find_spec("gymnasium") is not None
HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_NUMPY, "requires NumPy")
class TestRolloutMath(unittest.TestCase):
    """Check time limits, terminal transitions and rollouts ending mid-episode."""

    def test_gae_boundaries(self):
        """Only true terminations suppress bootstrap, and neither boundary leaks a trace."""
        import numpy as np
        from aidge_rl.algorithms._ppo_math import generalized_advantage

        a, returns = generalized_advantage(
            np.array([1., 2., 3., 4.]), np.array([0., 1., 2., 3.]), np.array([1., 4., 99., 10.]),
            np.array([False, False, True, False]), np.array([False, True, False, False]), 0.5, 0.5,
        )
        np.testing.assert_array_equal(a, [2.25, 3., 1., 6.])
        np.testing.assert_array_equal(returns, [2.25, 4., 3., 9.])


@unittest.skipUnless(HAS_AIDGE and HAS_TORCH, "requires Aidge PPO extra and PyTorch")
class TestFixedMinibatch(unittest.TestCase):
    """Compare native Aidge and Torch on the same continuous PPO update."""

    def test_loss_gradients_and_adam_step(self):
        """Check multiple actions, active clipped branches, entropy and critic updates."""
        import numpy as np
        import torch
        from aidge_rl.algorithms._ppo_graph import PPOGraph
        from aidge_rl.algorithms._ppo_math import gaussian_log_prob
        from aidge_rl.algorithms.ppo import PPOConfig

        for value_clip, norm_limit, epsilon in (
            (None, 0.5, 1e-5), (0.2, 0.25, 1e-4), (None, None, 1e-8),
        ):
            with self.subTest(value_clip=value_clip, norm_limit=norm_limit):
                config = PPOConfig(
                    hidden_sizes=(), entropy_coef=0.03, value_clip=value_clip,
                    max_grad_norm=norm_limit, adam_epsilon=epsilon,
                )
                model = PPOGraph(2, 2, config, np.random.default_rng(42))

                def params(name):
                    """Fetch the native FC weights and bias in port order."""
                    node = model._training_graph.get_node(name)
                    return [port.node.get_operator().get_output(0) for port in node.inputs()[1:]]

                aidge_params = [
                    *params("actor_fc0"), *params("critic_fc0"), model.log_std.get_operator().get_output(0),
                ]
                tw, tb, vw, vb, log_std = [
                    torch.tensor(np.array(p), requires_grad=True) for p in aidge_params
                ]
                adam = torch.optim.Adam(
                    [tw, tb, vw, vb, log_std], lr=config.learning_rate, eps=config.adam_epsilon
                )
                np.testing.assert_array_equal(log_std.detach().numpy(), [0., 0.])
                obs = torch.tensor([[1., 2.], [-1., 1.], [0.5, -1.], [1., 0.2]])
                actions = torch.tensor([[0.2, -0.1], [0.8, 0.4], [-0.2, 0.3], [0.4, -0.5]])
                adv = torch.tensor([[0.5], [-0.4], [0.7], [-0.1]])
                returns = torch.tensor([[1.], [0.2], [-0.5], [2.]])
                mean, value = obs @ tw.T + tb, obs @ vw.T + vb
                dist = torch.distributions.Normal(mean, log_std.exp())
                logp = dist.log_prob(actions).sum(dim=-1, keepdim=True)
                old_logp = logp.detach() - torch.tensor([[1.4], [0.6], [0.7], [1.1]]).log()
                np.testing.assert_allclose(
                    gaussian_log_prob(mean.detach().numpy(), log_std.detach().numpy(), actions.numpy()),
                    logp.detach().numpy(), atol=1e-6,
                )
                old_value = value.detach() + torch.tensor([[0.4], [0.1], [-0.4], [1.]])
                ratio = (logp - old_logp).exp()
                policy_loss = -torch.minimum(adv * ratio, adv * ratio.clamp(0.8, 1.2)).mean()
                value_error = (value - returns).square()
                if value_clip is not None:
                    v_clip = old_value + (value - old_value).clamp(-value_clip, value_clip)
                    value_error = torch.maximum(value_error, (v_clip - returns).square())
                value_loss = 0.5 * value_error.mean()
                entropy = dist.entropy().sum(dim=-1).mean()
                expected = policy_loss + config.value_coef * value_loss - config.entropy_coef * entropy
                expected.backward()

                loss = model.forward_loss(*(v.numpy() for v in (obs, actions, old_logp, adv, returns, old_value)))
                np.testing.assert_allclose(np.asarray(loss), [expected.item()], rtol=2e-6)
                np.testing.assert_allclose(
                    [model.metrics["policy_loss"], model.metrics["value_loss"], model.metrics["entropy"]],
                    [policy_loss.item(), value_loss.item(), entropy.item()], rtol=2e-6,
                )
                model.backward(loss)
                for actual, ref in zip(aidge_params, (tw, tb, vw, vb, log_std)):
                    np.testing.assert_allclose(np.asarray(actual.grad), ref.grad.numpy(), rtol=2e-5, atol=1e-6)
                if config.max_grad_norm is not None:
                    norm = torch.nn.utils.clip_grad_norm_(
                        [tw, tb, vw, vb, log_std], config.max_grad_norm
                    )
                    self.assertGreater(norm.item(), config.max_grad_norm)
                model.update()
                for actual, ref in zip(aidge_params, (tw, tb, vw, vb, log_std)):
                    np.testing.assert_allclose(np.asarray(actual.grad), ref.grad.numpy(), rtol=2e-5, atol=1e-6)
                adam.step()
                for actual, ref in zip(aidge_params, (tw, tb, vw, vb, log_std)):
                    np.testing.assert_allclose(np.asarray(actual), ref.detach().numpy(), rtol=2e-5, atol=1e-6)
                mean, value = model.predict(obs[0].numpy())
                np.testing.assert_allclose(mean, (obs[0] @ tw.detach().T + tb.detach()).numpy(), atol=1e-6)
                np.testing.assert_allclose(value, (obs[0] @ vw.detach().T + vb.detach()).item(), atol=1e-6)


@unittest.skipUnless(HAS_AIDGE and HAS_GYM, "requires the Aidge PPO extra")
class TestNativeTraining(unittest.TestCase):
    """Exercise the Agent, Runner and Trainer on Gymnasium Pendulum."""

    def test_bootstrap_reuses_values_and_respects_boundaries(self):
        """Exercise bootstrap reuse, time limits, terminations and partial resets."""
        from unittest.mock import patch

        import numpy as np
        from gymnasium.spaces import Box
        from aidge_rl import Transition
        from aidge_rl.algorithms._ppo_math import generalized_advantage
        from aidge_rl.algorithms.ppo import PPO, PPOConfig

        config = PPOConfig(rollout_steps=4, minibatch_size=4, hidden_sizes=(8,), update_epochs=1)
        policy = PPO(observation_space=Box(-10, 10, (2,)), action_space=Box(-1, 1, (1,)),
                     config=config, seed=7)
        model = policy._model
        observations = np.arange(12, dtype=np.float32).reshape(6, 2) / 10
        critic = [model.predict(obs)[1] for obs in observations]

        def step(obs, successor, *, terminated=False, truncated=False):
            """Record one transition without implicitly resetting the policy."""
            action = policy.act(obs)
            policy.observe(Transition(obs, action, 1.0, successor, terminated, truncated))

        with patch.object(model, "predict_value", wraps=model.predict_value) as bootstrap:
            step(observations[0], observations[1])
            step(observations[1], observations[2], truncated=True)
            self.assertEqual(bootstrap.call_count, 1)
            self.assertEqual(policy._rollout[0].next_value, critic[1])
            self.assertEqual(policy._rollout[1].next_value, critic[2])

            policy.reset()
            successor = observations[4].copy()
            step(observations[3], successor)
            successor.fill(0)  # An environment can reuse its observation buffer.
            policy.reset()
            self.assertEqual(bootstrap.call_count, 2)
            self.assertTrue(policy._rollout[2].truncated)
            self.assertEqual(policy._rollout[2].next_value, critic[4])

            step(observations[5], None, terminated=True, truncated=True)
            self.assertEqual(policy._rollout[3].next_value, 0)
            policy.learn()
            self.assertEqual(bootstrap.call_count, 2)

            for obs, next_obs in zip(observations[:4], observations[1:]):
                step(obs, next_obs)
            expected = model.predict(observations[4])[1]
            with patch("aidge_rl.algorithms.ppo.generalized_advantage",
                       wraps=generalized_advantage) as gae:
                policy.learn()
            self.assertEqual(bootstrap.call_count, 3)
            self.assertEqual(gae.call_args.args[2][-1], expected)

    def test_seeded_training_and_partial_rollout(self):
        """Preserve partial rollouts across training calls and handle uneven minibatches."""
        import gymnasium as gym
        import numpy as np
        from aidge_rl.algorithms.ppo import PPO, PPOConfig

        env = gym.make("Pendulum-v1", max_episode_steps=8)
        self.addCleanup(env.close)
        cfg = PPOConfig(rollout_steps=10, minibatch_size=4, hidden_sizes=(8,), update_epochs=2)
        agent = Agent(PPO, observation_space=env.observation_space,
                      action_space=env.action_space, config=cfg, seed=7)
        probe = np.array([0., 1., 0.], dtype=np.float32)
        result = Trainer(agent, env).train(5, seed=7)
        self.assertEqual(result.actual_steps, 5)
        self.assertIsNone(agent.last_metrics)
        before = agent.act(probe, deterministic=True)
        result = Trainer(agent, env).train(35, seed=9)
        self.assertEqual(result.actual_steps, 35)
        self.assertEqual(agent.last_metrics["optimizer_steps"], 6)
        self.assertTrue(all(np.isfinite(v) for v in agent.last_metrics.values()))
        self.assertFalse(np.array_equal(before, agent.act(probe, deterministic=True)))

    def test_weight_reset_matches_initialization_and_restarts_learning(self):
        """Check default gains, custom initializers, and a fresh optimizer on reset."""
        import gymnasium as gym
        import numpy as np
        from aidge_rl.algorithms.ppo import PPO, PPOConfig

        env = gym.make("Pendulum-v1")
        self.addCleanup(env.close)
        cfg = PPOConfig(rollout_steps=4, minibatch_size=4, hidden_sizes=(8, 4), update_epochs=1)
        spaces = dict(observation_space=env.observation_space, action_space=env.action_space)
        agent = Agent(PPO, **spaces, config=cfg, seed=7)
        graph = agent.inference_graph

        def dense(name):
            """Read live inference parameter buffers from a named dense layer."""
            return [
                np.asarray(port.node.get_operator().get_output(0))
                for port in graph.get_node(name).inputs()[1:]
            ]

        for name, gain in (
            ("actor_fc0", np.sqrt(2)), ("actor_fc1", np.sqrt(2)), ("actor_fc2", 0.01),
            ("critic_fc0", np.sqrt(2)), ("critic_fc1", np.sqrt(2)), ("critic_fc2", 1.0),
        ):
            weights, bias = dense(name)
            gram = weights.T @ weights if weights.shape[0] >= weights.shape[1] else weights @ weights.T
            np.testing.assert_allclose(gram, gain**2 * np.eye(len(gram)), rtol=1e-6, atol=1e-6)
            np.testing.assert_array_equal(bias, np.zeros_like(bias))

        initial = [parameter.copy() for parameter in dense("actor_fc2")]
        Trainer(agent, env).train(5, seed=9)
        self.assertIsNotNone(agent.last_metrics)
        agent.reset_weights("xavier_uniform", actor_gain=0.25, bias=0.2, seed=5)
        weights, bias = dense("actor_fc2")
        self.assertLessEqual(np.abs(weights).max(), 0.25 * np.sqrt(6 / sum(weights.shape)))
        np.testing.assert_allclose(bias, 0.2)
        agent.reset_weights("xavier_normal", actor_gain=0.0, seed=5)
        np.testing.assert_array_equal(dense("actor_fc2")[0], 0)

        agent.reset_weights(seed=7)
        self.assertIsNone(agent.last_metrics)
        self.assertFalse(agent.implementation._rollout)
        np.testing.assert_array_equal(agent.implementation._model.log_std_array(), [0])
        for actual, expected in zip(dense("actor_fc2"), initial):
            np.testing.assert_array_equal(actual, expected)

        fresh = Agent(PPO, **spaces, config=cfg, seed=7)
        for policy in (agent, fresh):
            Trainer(policy, env).train(4, seed=17)
        for actual, expected in zip(
            agent.implementation._model.parameters, fresh.implementation._model.parameters
        ):
            np.testing.assert_array_equal(
                np.asarray(actual.get_operator().get_output(0)),
                np.asarray(expected.get_operator().get_output(0)),
            )
