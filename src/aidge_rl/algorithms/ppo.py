"""Single-environment continuous-action PPO with native Aidge training."""

from dataclasses import dataclass, replace

import numpy as np

from ._ppo_math import gaussian_log_prob, generalized_advantage


@dataclass(frozen=True)
class PPOConfig:
    """Hyperparameters for fixed-length rollouts and shuffled minibatch updates."""

    rollout_steps: int = 256
    minibatch_size: int = 64
    update_epochs: int = 4
    hidden_sizes: tuple[int, ...] = (64, 64)
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.0
    value_clip: float | None = None
    target_kl: float | None = None
    normalize_advantage: bool = True
    initial_log_std: float = 0.0
    adam_epsilon: float = 1e-5
    max_grad_norm: float | None = 0.5

    def __post_init__(self):
        """Check hyperparameters before allocating any model storage."""
        widths = tuple(self.hidden_sizes)
        object.__setattr__(self, "hidden_sizes", widths)
        sizes = (self.rollout_steps, self.minibatch_size, self.update_epochs, *widths)
        if any(isinstance(i, bool) or not isinstance(i, int) or i <= 0 for i in sizes):
            raise ValueError("PPO rollout, minibatch, epoch and layer sizes must be positive integers")
        if not (0 <= self.gamma <= 1 and 0 <= self.gae_lambda <= 1 and 0 < self.clip < 1):
            raise ValueError("Expected gamma and gae_lambda within [0, 1] and clip within (0, 1)")
        optional_positive = (self.value_clip, self.target_kl, self.max_grad_norm)
        positive = (self.learning_rate, self.adam_epsilon,
                    *(v for v in optional_positive if v is not None))
        if any(not np.isfinite(v) or v <= 0 for v in positive):
            raise ValueError("Learning rate, adam_epsilon, value_clip, target_kl and max_grad_norm must be finite and positive")
        if any(not np.isfinite(v) or v < 0 for v in (self.value_coef, self.entropy_coef)):
            raise ValueError("Loss coefficients must be finite and nonnegative")
        if not np.isfinite(self.initial_log_std):
            raise ValueError("initial_log_std must be finite")


@dataclass(frozen=True)
class _Sample:
    """Snapshot of one transition and its behavior-policy statistics."""

    obs: np.ndarray
    action: np.ndarray
    log_prob: float
    value: float
    reward: float
    next_value: float | None
    terminated: bool
    truncated: bool


class PPO:
    """Implement the native Agent contract for flat continuous Box spaces."""

    def __init__(self, *, observation_space, action_space, config=None, seed=None):
        """Initialize CPU models and RNG without taking ownership of an environment."""
        from gymnasium.spaces import Box

        for space in (observation_space, action_space):
            if (not isinstance(space, Box) or len(space.shape) != 1 or not space.shape[0]
                    or not np.issubdtype(space.dtype, np.floating)):
                raise ValueError("Native PPO requires flat floating-point Box spaces")
        from ._ppo_graph import PPOGraph

        self.config = PPOConfig() if config is None else config
        self.observation_space, self.action_space = observation_space, action_space
        self._rng = np.random.default_rng(seed)
        self._model = PPOGraph(observation_space.shape[0], action_space.shape[0], self.config, self._rng)
        self._rollout = []
        self._pending = None
        self._bootstrap_obs = None
        self.last_metrics = None

    @property
    def inference_graph(self):
        """Return the Aidge actor/critic view with mean and value output ports."""
        return self._model.inference_graph

    def reset_weights(self, method="orthogonal", *, hidden_gain=None, actor_gain=None,
                      critic_gain=None, bias=0.0, seed=None):
        """Start fresh training with new weights, biases, and Adam state.

        Orthogonal defaults match SB3 and CleanRL: gains are sqrt(2) for hidden
        layers, 0.01 for the actor output, and 1.0 for the critic output.
        Xavier uniform and Xavier normal use unit gains unless overridden.
        An explicit seed controls initialization independently of rollout sampling.
        This resets log_std to its configured initial value and clears rollout data.
        """
        rng = self._rng if seed is None else np.random.default_rng(seed)
        self._model.reset_weights(
            rng, method, hidden_gain=hidden_gain, actor_gain=actor_gain,
            critic_gain=critic_gain, bias=bias,
        )
        self._rollout.clear()
        self._bootstrap_obs = None
        self.reset()
        self.last_metrics = None

    def reset(self, *, stream_id=None, seed=None):
        """Reset episode-local state and cut a pending rollout trace at the boundary."""
        self._require_single_stream(stream_id)
        # A Trainer call can reset the env halfway through a rollout. Bootstrap
        # the old episode from its successor before accepting a reset observation.
        self._resolve_bootstrap(truncated=True)
        self._pending = None
        if seed is not None:
            self._rng = np.random.default_rng(seed)

    @staticmethod
    def _require_single_stream(stream_id):
        """Reject multi-agent interaction for this single-stream implementation."""
        if stream_id is not None:
            raise ValueError("Native PPO supports one environment stream")

    def _observation(self, obs):
        """Validate one vector observation in the model's float32 format."""
        obs = np.asarray(obs, dtype=np.float32)
        if obs.shape != self.observation_space.shape:
            raise ValueError(f"Expected observation shape {self.observation_space.shape}, got {obs.shape}")
        return obs

    def act(self, obs, *, info=None, stream_id=None, deterministic=False):
        """Sample a Gaussian action and clip the executed copy to the Box bounds."""
        self._require_single_stream(stream_id)
        obs = self._observation(obs)
        mean, value = self._model.predict(obs)
        if deterministic:
            self._pending = None
            return np.clip(mean, self.action_space.low, self.action_space.high).astype(self.action_space.dtype)
        log_std = self._model.log_std_array()
        action = mean + np.exp(log_std) * self._rng.standard_normal(mean.shape, dtype=np.float32)
        logp = gaussian_log_prob(mean, log_std, action).item()
        self._pending = (obs.copy(), action, logp, value)
        return np.clip(action, self.action_space.low, self.action_space.high).astype(self.action_space.dtype)

    def observe(self, transition, *, stream_id=None):
        """Store behavior-policy statistics and defer ordinary successor values."""
        self._require_single_stream(stream_id)
        if self._pending is None:
            raise RuntimeError("Observe requires a preceding stochastic act()")
        obs, action, logp, value = self._pending
        next_obs, next_value = None, 0.0
        if not transition.terminated:
            successor = self._observation(transition.next_obs)
            if transition.truncated:
                next_value = self._model.predict_value(successor)
            else:
                # Keep one snapshot until the next sample or update. Some
                # environments overwrite their observation buffer on step/reset.
                next_obs, next_value = successor.copy(), None
        self._resolve_bootstrap(obs, value)
        self._rollout.append(_Sample(
            obs, action, logp, value, transition.reward, next_value,
            transition.terminated, transition.truncated,
        ))
        self._bootstrap_obs = next_obs
        self._pending = None

    def _resolve_bootstrap(self, obs=None, value=None, *, truncated=False):
        """Resolve the last sample's outstanding bootstrap under the rollout policy."""
        if self._bootstrap_obs is None:
            return
        # The next action already evaluated the critic under the same weights.
        # Check continuity because callers can also feed transitions directly.
        if obs is None or not np.array_equal(obs, self._bootstrap_obs):
            value = self._model.predict_value(self._bootstrap_obs)
        self._rollout[-1] = replace(self._rollout[-1], next_value=value, truncated=truncated)
        self._bootstrap_obs = None

    def learn(self):
        """Update from one complete rollout and return diagnostics when available."""
        if len(self._rollout) < self.config.rollout_steps:
            return None
        # At a rollout cut the next action will use updated weights, so compute
        # the final bootstrap now, under the same policy as the sampled rollout.
        self._resolve_bootstrap()
        steps = self._rollout
        obs = np.stack([s.obs for s in steps])
        actions = np.stack([s.action for s in steps])
        old_logp = np.array([s.log_prob for s in steps], dtype=np.float32)
        values = np.array([s.value for s in steps], dtype=np.float32)
        advantages, returns = generalized_advantage(
            np.array([s.reward for s in steps], dtype=np.float32),
            values, np.array([s.next_value for s in steps], dtype=np.float32),
            np.array([s.terminated for s in steps]), np.array([s.truncated for s in steps]),
            self.config.gamma, self.config.gae_lambda,
        )
        self._rollout = []
        minibatches, sample_count = 0, 0
        totals = dict.fromkeys(("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction"), 0.0)
        stopped = False
        for _ in range(self.config.update_epochs):
            order = self._rng.permutation(len(steps))
            for start in range(0, len(steps), self.config.minibatch_size):
                ids = order[start:start + self.config.minibatch_size]
                adv = advantages[ids]
                if self.config.normalize_advantage and len(ids) > 1:
                    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                loss = self._model.forward_loss(
                    obs[ids], actions[ids], old_logp[ids, None], adv[:, None],
                    returns[ids, None], values[ids, None],
                )
                metrics = self._model.metrics
                for name in totals:
                    totals[name] += len(ids) * metrics[name]
                sample_count += len(ids)
                if self.config.target_kl is not None and metrics["approx_kl"] > self.config.target_kl:
                    stopped = True
                    break
                self._model.backward(loss)
                self._model.update()
                minibatches += 1
            if stopped:
                break

        variance = returns.var()
        self.last_metrics = {name: value / sample_count for name, value in totals.items()}
        self.last_metrics.update(
            optimizer_steps=minibatches,
            early_stop=stopped,
            explained_variance=float(1 - (returns - values).var() / variance) if variance else float("nan"),
        )
        return self.last_metrics.copy()
