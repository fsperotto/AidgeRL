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
                dense.append((layer, in_size, out_size))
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
        for layer, in_size, out_size in actor_dense + critic_dense:
            bound = np.sqrt(6.0 / (in_size + out_size))
            weights = rng.uniform(-bound, bound, size=(out_size, in_size))
            for port, value in zip(layer.inputs()[1:], (weights, np.zeros(out_size))):
                port.node.get_operator().get_output(0).copy_from(_tensor(value))

        # Separate scheduler-owned buffers keep rollout and minibatch dimensions independent.
        infer_actor, infer_actor_dense = network("actor", act_dim)
        infer_critic, infer_critic_dense = network("critic", 1)
        self._inference_graph = ai.GraphView().push(*infer_actor, *infer_critic)
        self._inference_graph.set_ordered_inputs([ai.Port(infer_actor[0], 0), ai.Port(infer_critic[0], 0)])
        self._inference_graph.set_ordered_outputs([ai.Port(infer_actor[-1], 0), ai.Port(infer_critic[-1], 0)])
        self._inference_graph.compile("cpu", ai.dtype.float32, dims=[[1, obs_dim], [1, obs_dim]])
        self._inference_weights = []
        for (src, _, _), (dst, _, _) in zip(
            actor_dense + critic_dense, infer_actor_dense + infer_critic_dense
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
        self.optimizer = learning.Adam(epsilon=config.adam_epsilon)
        self.optimizer.set_learning_rate_scheduler(learning.constant_lr(config.learning_rate))
        self.optimizer.set_parameters(list(self.parameters))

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
        mean, value = self.inference.forward(data=[obs, obs])
        return np.array(mean)[0], float(np.asarray(value).item())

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
