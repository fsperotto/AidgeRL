"""Native Aidge models and the bridged PPO objective."""

import aidge_backend_cpu  # noqa: F401
import aidge_core as ai
import aidge_learning as learning
import numpy as np
from aidge_backend_python_bridge import attach

from ._ppo_math import ppo_gradients, ppo_loss


def _tensor(value):
    """Copy a float32 minibatch into Aidge storage."""
    return ai.Tensor(np.ascontiguousarray(value, dtype=np.float32))


def _dense_weights(rng, shape, method, gain):
    """Sample a dense matrix in Aidge's (out_features, in_features) layout."""
    rows, cols = shape
    if method == "orthogonal":
        # QR gives orthonormal columns. Transpose wide matrices to initialize rows.
        q, r = np.linalg.qr(rng.standard_normal((max(rows, cols), min(rows, cols))))
        q *= np.where(np.diag(r) < 0, -1, 1)
        return gain * (q.T if rows < cols else q)
    if method == "xavier_uniform":
        bound = gain * np.sqrt(6.0 / (rows + cols))
        return rng.uniform(-bound, bound, size=shape)
    return rng.normal(0.0, gain * np.sqrt(2.0 / (rows + cols)), size=shape)


class PPOGraph:
    """Own training and inference graph views with synchronized parameters."""

    def __init__(self, obs_dim, act_dim, config, rng):
        """Construct native fully connected networks and a scalar training objective."""
        self.metrics = None

        def network(name, width):
            nodes = []
            dense = []
            in_size = obs_dim
            for i, out_size in enumerate((*config.hidden_sizes, width)):
                layer = ai.FC(in_size, out_size, name=f"{name}_fc{i}")
                if nodes:
                    nodes[-1].link_to(layer)
                nodes.append(layer)
                dense.append(layer)
                if i < len(config.hidden_sizes):
                    activation = ai.Tanh(f"{name}_tanh{i}")
                    layer.link_to(activation)
                    nodes.append(activation)
                in_size = out_size
            return nodes, dense

        actor, actor_dense = network("actor", act_dim)
        critic, critic_dense = network("critic", 1)
        self.log_std = ai.Producer(_tensor(np.full(act_dim, config.initial_log_std)), "log_std")
        loss = ai.GenericOperator("PPOLoss", nb_data=8, nb_param=0, nb_out=1, name="ppo_loss")
        actor[-1].link_to(loss, 0, 0)
        self.log_std.link_to(loss, 0, 1)
        critic[-1].link_to(loss, 0, 2)

        def forward(*inputs):
            total, self.metrics = ppo_loss(inputs, config)
            if not np.isfinite(total):
                raise FloatingPointError("PPO loss is non-finite")
            return np.array([total], dtype=np.float32)

        def backward(inputs, outputs, grad_outputs):
            scale = grad_outputs[0][0]
            grads = tuple(np.asarray(scale * g, dtype=np.float32) for g in ppo_gradients(inputs, config))
            if not all(np.isfinite(g).all() for g in grads):
                raise FloatingPointError("PPO gradient is non-finite")
            return (*grads, None, None, None, None, None)

        training = ai.GraphView().push(*actor, *critic, self.log_std, loss)
        model_inputs = [ai.Port(actor[0], 0), ai.Port(critic[0], 0)]
        training.set_ordered_inputs([*model_inputs, *(ai.Port(loss, i) for i in range(3, 8))])
        training.set_ordered_outputs([ai.Port(loss, 0)])
        attach(
            loss, forward, backward=backward,
            infer_shapes=lambda _: [[1]], infer_dtypes=lambda _: [ai.dtype.float32],
        )
        training.compile(
            "cpu", ai.dtype.float32,
            dims=[[1, obs_dim], [1, obs_dim], [1, act_dim], *([[1, 1]] * 4)],
        )

        # Separate scheduler-owned buffers keep rollout and minibatch dimensions independent.
        infer_actor, infer_actor_dense = network("actor", act_dim)
        infer_critic, infer_critic_dense = network("critic", 1)
        self._inference_graph = ai.GraphView().push(*infer_actor, *infer_critic)
        self._inference_graph.set_ordered_inputs([ai.Port(infer_actor[0], 0), ai.Port(infer_critic[0], 0)])
        self._inference_graph.set_ordered_outputs([ai.Port(infer_actor[-1], 0), ai.Port(infer_critic[-1], 0)])
        self._inference_graph.compile("cpu", ai.dtype.float32, dims=[[1, obs_dim], [1, obs_dim]])

        # Bootstrap values need only the critic. Give its scheduler separate
        # nodes so connecting an input here cannot change the rollout graph.
        bootstrap, bootstrap_dense = network("bootstrap_critic", 1)
        bootstrap_graph = ai.GraphView().push(*bootstrap)
        bootstrap_graph.set_ordered_inputs([ai.Port(bootstrap[0], 0)])
        bootstrap_graph.set_ordered_outputs([ai.Port(bootstrap[-1], 0)])
        bootstrap_graph.compile("cpu", ai.dtype.float32, dims=[[1, obs_dim]])
        self._critic_inference = ai.SequentialScheduler(bootstrap_graph)

        self._inference_weights = []
        for src, dst in zip(
            actor_dense + critic_dense + critic_dense,
            infer_actor_dense + infer_critic_dense + bootstrap_dense,
        ):
            for a, b in zip(src.inputs()[1:], dst.inputs()[1:]):
                self._inference_weights.append((
                    a.node.get_operator().get_output(0), b.node.get_operator().get_output(0)
                ))
        self._inference_dirty = True
        self.inference = ai.SequentialScheduler(self._inference_graph)
        self._training_graph = training
        self._training_batch = None
        self.training = ai.SequentialScheduler(training)
        self.parameters = tuple(ai.producers(training))
        self._max_grad_norm = config.max_grad_norm
        self._config = config
        self._actor_dense = actor_dense
        self._critic_dense = critic_dense
        self.reset_weights(rng)

    def reset_weights(self, rng, method="orthogonal", *, hidden_gain=None,
                      actor_gain=None, critic_gain=None, bias=0.0):
        """Reinitialize model parameters and start fresh Adam state."""
        if method not in ("orthogonal", "xavier_uniform", "xavier_normal"):
            raise ValueError("Expected orthogonal, xavier_uniform, or xavier_normal initialization")
        default_hidden = np.sqrt(2.0) if method == "orthogonal" else 1.0
        default_actor = 0.01 if method == "orthogonal" else 1.0
        hidden_gain = default_hidden if hidden_gain is None else hidden_gain
        actor_gain = default_actor if actor_gain is None else actor_gain
        critic_gain = 1.0 if critic_gain is None else critic_gain
        if any(not np.isfinite(gain) or gain < 0 for gain in (hidden_gain, actor_gain, critic_gain)):
            raise ValueError("Initialization gains must be finite and nonnegative")
        if not np.isfinite(bias):
            raise ValueError("Initial bias must be finite")

        for layers, output_gain in ((self._actor_dense, actor_gain), (self._critic_dense, critic_gain)):
            for i, layer in enumerate(layers):
                weight, bias_tensor = (
                    port.node.get_operator().get_output(0) for port in layer.inputs()[1:]
                )
                gain = output_gain if i == len(layers) - 1 else hidden_gain
                weights = _dense_weights(rng, tuple(weight.dims), method, gain)
                weight.copy_from(_tensor(weights))
                bias_tensor.copy_from(_tensor(np.full(bias_tensor.dims, bias)))

        config = self._config
        self.log_std_array().fill(config.initial_log_std)
        self.optimizer = learning.Adam(epsilon=config.adam_epsilon)
        self.optimizer.set_learning_rate_scheduler(learning.constant_lr(config.learning_rate))
        self.optimizer.set_parameters(list(self.parameters))
        self.optimizer.reset_grad()
        self.metrics = None
        self._inference_dirty = True
        self._sync_inference()

    def _sync_inference(self):
        """Copy training weights to the inference buffers once after updates."""
        if self._inference_dirty:
            for src, dst in self._inference_weights:
                dst.copy_from(src)
            self._inference_dirty = False

    @property
    def inference_graph(self):
        """Return the inference view with the latest trained weights."""
        self._sync_inference()
        return self._inference_graph

    def predict(self, observation):
        """Evaluate native actor and critic nodes and snapshot their outputs."""
        self._sync_inference()
        obs = _tensor(observation[None, :])
        # The rollout graph is compiled for batch one, independent of the
        # minibatch graph, so its dimensions are already propagated.
        mean, value = self.inference.forward(False, data=[obs, obs])
        return np.array(mean)[0], float(np.asarray(value).item())

    def predict_value(self, observation):
        """Evaluate only the value head for an outstanding bootstrap."""
        self._sync_inference()
        obs = _tensor(observation[None, :])
        (value,) = self._critic_inference.forward(False, data=[obs])
        return float(np.asarray(value).item())

    def log_std_array(self):
        """Read the trainable action log standard deviation."""
        return np.asarray(self.log_std.get_operator().get_output(0))

    def forward_loss(self, obs, actions, old_logp, advantages, returns, old_value):
        """Evaluate one minibatch and retain its Aidge tensors for backward."""
        obs = _tensor(obs)
        data = [obs, obs, *map(_tensor, (actions, old_logp, advantages, returns, old_value))]
        batch = obs.dims[0]
        if batch != self._training_batch:
            # Replace previously connected tensors before changing dimensions.
            self.training.connect_inputs(data)
            self._training_graph.forward_dims([value.dims for value in data])
            self.training.clear_scheduling()
            self._training_batch = batch
        self.optimizer.reset_grad()
        self.metrics = None
        (loss,) = self.training.forward(False, data=data)
        if self.metrics is None:
            raise RuntimeError("The Aidge schedule did not execute PPOLoss")
        return loss

    def backward(self, loss):
        """Seed the scalar objective and let Aidge propagate parameter gradients."""
        loss.grad.copy_from(_tensor([1]))
        self.training.backward()

    def update(self):
        """Clip the joint gradient norm, then apply Adam to the Producers."""
        limit = self._max_grad_norm
        if limit is not None:
            gradients = []
            for node in self.parameters:
                value = node.get_operator().get_output(0)
                if value.has_grad():
                    gradients.append(np.asarray(value.grad))
            norm = np.sqrt(sum(np.einsum("i,i->", grad.ravel(), grad.ravel(), dtype=np.float64)
                               for grad in gradients))
            if not np.isfinite(norm):
                raise FloatingPointError("PPO parameter gradient norm is non-finite")
            scale = min(1.0, limit / (norm + 1e-6))
            if scale < 1.0:
                for grad in gradients:
                    np.multiply(grad, scale, out=grad)
        self.optimizer.update()
        self._inference_dirty = True
