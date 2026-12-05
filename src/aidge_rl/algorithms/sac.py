"""Native CPU Soft Actor-Critic for a single continuous-control stream."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SACConfig:
    """Hyperparameters for twin critics and a fixed entropy temperature."""

    buffer_size: int = 1_000_000
    batch_size: int = 256
    learning_starts: int = 5_000
    hidden_size: int = 256
    learning_rate: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005
    alpha: float = 0.2

    def __post_init__(self):
        """Validate replay capacity and optimization parameters."""
        counts = (self.buffer_size, self.batch_size, self.hidden_size)
        if any(type(n) is not int or n < 1 for n in counts) or self.batch_size > self.buffer_size:
            raise ValueError("SAC requires positive integer sizes and batch_size <= buffer_size")
        if type(self.learning_starts) is not int or self.learning_starts < 0:
            raise ValueError("learning_starts must be a nonnegative integer")
        if not (0 <= self.gamma <= 1 and 0 < self.tau <= 1 and 0 <= self.alpha < np.inf
                and 0 < self.learning_rate < np.inf):
            raise ValueError("Invalid SAC discount, target smoothing, temperature, or learning rate")


def _sample_policy(output, scale, bias, noise):
    """Sample actions and log density using a stable tanh Jacobian."""
    mean, raw_logstd = np.split(output, 2, axis=1)
    squashed_logstd = np.tanh(raw_logstd)
    logstd = -1.5 + 3.5 * squashed_logstd  # CleanRL interval [-5, 2].
    std = np.exp(logstd)
    u = mean + std * noise
    unit = np.tanh(u)
    log_jacobian = 2 * (np.log(2) - u - np.logaddexp(0, -2 * u))
    logp = (-0.5 * (noise**2 + np.log(2 * np.pi)) - logstd
            - log_jacobian - np.log(scale)).sum(axis=1, keepdims=True, dtype=np.float32)
    return unit * scale + bias, logp, unit, std, squashed_logstd


def _policy_gradient(unit, std, squashed_logstd, noise, action_grad, scale, alpha):
    """Differentiate mean(alpha * log pi - min Q) through reparameterization."""
    du = 2 * alpha * unit - action_grad * scale * (1 - unit**2)
    dlogstd = (du * noise * std - alpha) * 3.5 * (1 - squashed_logstd**2)
    return np.concatenate((du, dlogstd), axis=1) / len(unit)


class SAC:
    """Train and act through the single-stream Agent and Trainer contracts."""

    def __init__(self, *, observation_space, action_space, config=None, seed=None):
        """Initialize native networks and an owned, preallocated replay buffer."""
        from gymnasium.spaces import Box
        from ._sac_graph import MLP

        for space in (observation_space, action_space):
            if (not isinstance(space, Box) or len(space.shape) != 1 or not space.shape[0]
                    or not np.issubdtype(space.dtype, np.floating)):
                raise ValueError("SAC requires flat floating-point Box spaces")
        if (not np.isfinite(action_space.low).all() or not np.isfinite(action_space.high).all()
                or np.any(action_space.high <= action_space.low)):
            raise ValueError("SAC requires finite ordered action bounds")

        cfg = self.config = SACConfig() if config is None else config
        self._rng = np.random.default_rng(seed)
        self._action_dtype = action_space.dtype
        self._scale = ((action_space.high - action_space.low) / 2).astype(np.float32)
        self._bias = ((action_space.high + action_space.low) / 2).astype(np.float32)
        self._obs_dim = observation_space.shape[0]
        self._act_dim = action_space.shape[0]
        q_inputs = self._obs_dim + self._act_dim
        self._actor = MLP(self._obs_dim, 2 * self._act_dim, cfg.hidden_size,
                          cfg.batch_size, self._rng, cfg.learning_rate)
        self._policy = MLP(self._obs_dim, 2 * self._act_dim, cfg.hidden_size, 1, self._rng)
        self._policy.copy_from(self._actor)
        self._critics = [MLP(q_inputs, 1, cfg.hidden_size, cfg.batch_size,
                             self._rng, cfg.learning_rate) for _ in range(2)]
        self._targets = [MLP(q_inputs, 1, cfg.hidden_size, cfg.batch_size,
                             self._rng) for _ in range(2)]
        for target, critic in zip(self._targets, self._critics):
            target.copy_from(critic)

        self._replay = tuple(np.empty((cfg.buffer_size, width), dtype=np.float32)
                             for width in (self._obs_dim, self._act_dim, 1, self._obs_dim, 1))
        self._steps = self._updated_at = 0
        self._dirty = False

    @staticmethod
    def _single(stream_id):
        """Reject requests to share a replay stream across environments."""
        if stream_id is not None:
            raise ValueError("Native SAC supports a single environment stream")

    def reset(self, *, stream_id=None, seed=None):
        """Retain replay, model weights and optimizer state at episode boundaries."""
        self._single(stream_id)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

    def act(self, obs, *, info=None, stream_id=None, deterministic=False):
        """Draw a bounded action or use the squashed policy mean in evaluation."""
        self._single(stream_id)
        if not deterministic and self._steps < self.config.learning_starts:
            return (self._bias + self._scale * self._rng.uniform(-1, 1, self._act_dim)).astype(
                self._action_dtype)
        if self._dirty:
            self._policy.copy_from(self._actor)
            self._dirty = False
        outputs = self._policy.forward(np.asarray(obs).reshape(1, self._obs_dim))
        if deterministic:
            action = np.tanh(outputs[:, :self._act_dim]) * self._scale + self._bias
        else:
            action, *_ = _sample_policy(outputs, self._scale, self._bias, self._noise(1))
        return action[0].astype(self._action_dtype)

    def observe(self, transition, *, stream_id=None):
        """Copy the actual successor, masking bootstrap only for true terminations."""
        self._single(stream_id)
        slot = self._steps % self.config.buffer_size
        successor = transition.next_obs
        if transition.terminated and successor is None:
            successor = 0.0  # Terminal successors are masked out of the target.
        for array, value in zip(self._replay, (transition.obs, transition.action, transition.reward,
                                              successor, transition.terminated)):
            array[slot] = value
        self._steps += 1

    def _noise(self, batch):
        """Generate Gaussian noise for reparameterized sampling."""
        return self._rng.standard_normal((batch, self._act_dim), dtype=np.float32)

    def learn(self):
        """Apply one critic and actor update and then move both targets."""
        cfg = self.config
        size = min(self._steps, cfg.buffer_size)
        if (self._steps <= cfg.learning_starts or size < cfg.batch_size
                or self._steps == self._updated_at):
            return None
        indices = self._rng.integers(size, size=cfg.batch_size)
        obs, actions, rewards, next_obs, terminated = (array[indices] for array in self._replay)
        next_actions, logp, *_ = _sample_policy(self._actor.forward(next_obs), self._scale,
                                               self._bias, self._noise(cfg.batch_size))
        next_input = np.concatenate((next_obs, next_actions), axis=1)
        q1, q2 = (target.forward(next_input) for target in self._targets)
        # Each replay row has its own reward, terminal mask and entropy term.
        target = rewards + cfg.gamma * (1 - terminated) * (np.minimum(q1, q2) - cfg.alpha * logp)
        critic_loss = 0.0
        current_input = np.concatenate((obs, actions), axis=1)
        for critic in self._critics:
            residual = critic.forward(current_input) - target
            critic_loss += float(np.mean(residual**2))
            critic.backward(2 * residual / cfg.batch_size)
            critic.optimizer.update()

        noise = self._noise(cfg.batch_size)
        sampled, logp, unit, std, logstd = _sample_policy(self._actor.forward(obs), self._scale,
                                                        self._bias, noise)
        policy_input = np.concatenate((obs, sampled), axis=1)
        values, gradients = [], []
        for critic in self._critics:
            values.append(critic.forward(policy_input))
            critic.backward(np.ones_like(values[-1]))
            # Use dQ/da only. The critic parameters are frozen for the actor update.
            gradients.append(np.asarray(critic.input.grad)[:, self._obs_dim:])
        dq = np.where(values[0] <= values[1], gradients[0], gradients[1])
        self._actor.backward(_policy_gradient(unit, std, logstd, noise,
                                              dq, self._scale, cfg.alpha))
        self._actor.optimizer.update()
        for target_net, critic in zip(self._targets, self._critics):
            target_net.copy_from(critic, cfg.tau)
        self._dirty = True
        self._updated_at = self._steps
        return {"actor_loss": float(np.mean(cfg.alpha * logp - np.minimum(*values))),
                "critic_loss": critic_loss}
