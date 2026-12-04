"""NumPy targets and local derivatives for continuous-action PPO."""

import numpy as np


def gaussian_log_prob(mean, log_std, action):
    """Return one joint log-probability per sampled action, as a column."""
    scaled = (action - mean) * np.exp(-log_std)
    return (-0.5 * (scaled**2 + 2 * log_std + np.log(2 * np.pi))).sum(
        axis=-1, keepdims=True
    )


def generalized_advantage(rewards, values, next_values, terminated, truncated, gamma, lam):
    """Bootstrap on truncation and cut the trace at any episode boundary."""
    deltas = rewards + gamma * np.where(terminated, 0, next_values) - values
    advantages = np.empty_like(deltas)
    tail = 0.0
    for i in reversed(range(len(deltas))):
        continuation = 0.0 if terminated[i] or truncated[i] else tail
        tail = deltas[i] + gamma * lam * continuation
        advantages[i] = tail
    return advantages, advantages + values


def policy_objective(mean, log_std, actions, old_logp, advantages, clip):
    """Compute clipped policy loss, diagnostics and the derivative w.r.t. log-probability."""
    log_ratio = gaussian_log_prob(mean, log_std, actions) - old_logp
    ratio = np.exp(log_ratio)
    plateau = ((advantages > 0) & (ratio > 1 + clip)) | (
        (advantages < 0) & (ratio < 1 - clip)
    )
    loss = -np.minimum(advantages * ratio, advantages * np.clip(ratio, 1 - clip, 1 + clip))
    grad_logp = -np.where(plateau, 0, advantages * ratio) / advantages.size
    return loss.mean(), (np.expm1(log_ratio) - log_ratio).mean(), (
        np.abs(ratio - 1) > clip
    ).mean(), grad_logp


def value_objective(value, returns, old_value, clip):
    """Return the half-MSE (optionally with PPO value clipping) and its derivative."""
    residual = value - returns
    square = residual**2
    if clip is not None:
        change = value - old_value
        clipped_square = (old_value + np.clip(change, -clip, clip) - returns)**2
        outside = np.abs(change) > clip
        residual = np.where(outside & (clipped_square > square), 0, residual)
        # Match the equal-branch subgradient of torch.maximum.
        residual = np.where(outside & (clipped_square == square), 0.5 * residual, residual)
        square = np.maximum(square, clipped_square)
    return 0.5 * square.mean(), residual / value.size


def ppo_loss(inputs, config):
    """Return the differentiable scalar objective and per-minibatch diagnostics."""
    mean, log_std, value, actions, old_logp, advantages, returns, old_value = inputs
    policy, kl, clip_fraction, _ = policy_objective(
        mean, log_std, actions, old_logp, advantages, config.clip
    )
    critic, _ = value_objective(value, returns, old_value, config.value_clip)
    entropy = (log_std + 0.5 * (1 + np.log(2 * np.pi))).sum()
    total = policy + config.value_coef * critic - config.entropy_coef * entropy
    return total, {
        "policy_loss": float(policy), "value_loss": float(critic), "entropy": float(entropy),
        "approx_kl": float(kl), "clip_fraction": float(clip_fraction),
    }


def ppo_gradients(inputs, config):
    """Return local VJPs for the three differentiable training inputs at unit seed."""
    mean, log_std, value, actions, old_logp, advantages, returns, old_value = inputs
    _, _, _, dlogp = policy_objective(mean, log_std, actions, old_logp, advantages, config.clip)
    _, dv = value_objective(value, returns, old_value, config.value_clip)
    delta = actions - mean
    inv_var = np.exp(-2 * log_std)
    dmean = dlogp * delta * inv_var
    dstd = np.sum(dlogp * (delta**2 * inv_var - 1), axis=0) - config.entropy_coef
    return dmean, dstd, config.value_coef * dv
