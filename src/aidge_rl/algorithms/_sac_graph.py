"""Fixed-batch Aidge MLPs for native SAC."""

import aidge_backend_cpu  # noqa: F401
import aidge_core as ai
import aidge_learning as learning
import numpy as np


def _tensor(value):
    """Wrap contiguous float32 data for the CPU scheduler."""
    return ai.Tensor(np.ascontiguousarray(value, dtype=np.float32))


class MLP:
    """Own a fixed-shape graph, its parameter buffers and optional Adam."""

    def __init__(self, inputs, outputs, width, batch, rng, lr=None):
        """Build two ReLU hidden layers and initialize their dense parameters."""
        layers = (ai.FC(inputs, width, name="fc0"),
                  ai.FC(width, width, name="fc1"),
                  ai.FC(width, outputs, name="fc2"))
        self.graph = ai.sequential([layers[0], ai.ReLU(), layers[1], ai.ReLU(), layers[2]])
        self.graph.compile("cpu", ai.dtype.float32, dims=[[batch, inputs]])
        self.scheduler = ai.SequentialScheduler(self.graph)
        self.parameters = []
        self.input = None
        self.output = None
        for layer, fan_in in zip(layers, (inputs, width, width)):
            bound = 1 / np.sqrt(fan_in)
            for port in layer.inputs()[1:]:
                value = port.node.get_operator().get_output(0)
                value.copy_from(_tensor(rng.uniform(-bound, bound, tuple(value.dims))))
                self.parameters.append(value)
        self.optimizer = None
        if lr is not None:
            self.optimizer = learning.Adam(epsilon=1e-8)
            self.optimizer.set_learning_rate_scheduler(learning.constant_lr(lr))
            self.optimizer.set_parameters(list(ai.producers(self.graph)))

    def forward(self, values):
        """Return a view valid until the next forward on this graph."""
        self.input = _tensor(values)
        (self.output,) = self.scheduler.forward(False, data=[self.input])
        return np.asarray(self.output)

    def backward(self, grad):
        """Propagate an externally computed output gradient."""
        self.optimizer.reset_grad()
        self.output.grad.copy_from(_tensor(grad))
        self.scheduler.backward()

    def copy_from(self, source, tau=1.0):
        """Copy or Polyak-average matching weights and biases."""
        for dst, src in zip(self.parameters, source.parameters, strict=True):
            if tau == 1:
                dst.copy_from(src)
            else:
                value = np.asarray(dst)
                value[:] += tau * (np.asarray(src) - value)
