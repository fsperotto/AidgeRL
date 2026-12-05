"""
sac_aidge.py
-----------

Historical SAC prototype. For the maintained CPU learner, use
aidge_rl.algorithms.sac.SAC with Agent and Trainer.
Public entry point:
      main() Triggers the training of the model

Documentation for the algorithm can be found at: https://spinningup.openai.com/en/latest/algorithms/sac.html
Original paper from Haarnoja & al: https://arxiv.org/abs/1801.01290
    
CLI usage
---------
  Single run:
  python src/algorithms/sac/sac_aidge.py --gym_id LunarLanderContinuous-v3 --total-timesteps 20000

"""
import os
import csv
import time
import random
from datetime import datetime

import gymnasium as gym
import numpy as np
import aidge_core
import aidge_learning
import aidge_onnx
from tqdm import tqdm

from dataclasses import dataclass
import tyro


@dataclass
class SACArgs:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = 1
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""
    capture_video: bool = False
    """whether to capture videos of the agent performances (check out `videos` folder)"""
    logcsv: bool = True
    """whether to log results in a csv"""
    save_onnx_freq: int = 10
    """saving frequency of the models"""

    # Algorithm specific arguments
    gym_id: str = "LunarLanderContinuous-v3"
    """the environment id of the task"""
    total_timesteps: int = 5100
    """total timesteps of the experiments"""
    num_envs: int = 1
    """the number of parallel game environments"""
    buffer_size: int = int(1e6)
    """the replay memory buffer size"""
    gamma: float = 0.99
    """the discount factor gamma"""
    tau: float = 0.005
    """target smoothing coefficient (default: 0.005)"""
    batch_size: int = 256
    """the batch size of sample from the reply memory"""
    learning_starts: int = 5e3
    """timestep to start learning"""
    hidden_size: int = 128
    """sizes of the hidden layers of the networks"""
    policy_lr: float = 3e-4
    """the learning rate of the policy network optimizer"""
    q_lr: float = 1e-3
    """the learning rate of the Q network network optimizer"""
    policy_frequency: int = 2
    """the frequency of training policy (delayed)"""
    target_network_frequency: int = 1  # Denis Yarats' implementation delays this by 2.
    """the frequency of updates for the target nerworks"""
    alpha: float = 0.2
    """Entropy regularization coefficient."""
    autotune: bool = False
    """automatic tuning of the entropy coefficient"""

def Tensor(array, dtype=aidge_core.dtype.float32, backend="cpu"):
    Tensor = aidge_core.Tensor(array)
    Tensor.set_backend(backend)
    Tensor.set_datatype(dtype)
    return Tensor

BACKEND = "cpu"
if BACKEND == "cpu":
    import aidge_backend_cpu
else:
    import aidge_backend_cuda


class Normal:
    """Class for Normal distribution

    This class represents a Normal distribution

    Attributes:
        loc (numpy.ndarray): location parameter, the mean of the distribution
        scale (numpy.ndarray): scale parameter, the std of the distribution
    """
    def __init__(self, loc, scale):
        self.loc = loc.numpy() if hasattr(loc, 'numpy') else np.array(loc)
        self.scale = scale.numpy() if hasattr(scale, 'numpy') else np.array(scale)

        if np.any(self.scale <= 0):
            raise ValueError("scale (standard deviation) must be strictly positive.")

        if self.loc.shape != self.scale.shape:
            raise ValueError(f"loc shape {self.loc.shape} must match scale shape {self.scale.shape}")

        if self.loc.ndim == 1:
            self.event_shape = self.loc.shape[0]
            self.batch_shape = ()
        elif self.loc.ndim == 2:
            self.batch_shape = self.loc.shape[:-1]
            self.event_shape = self.loc.shape[-1]
        else:
            raise ValueError(f"loc must be 1D or 2D. Got shape {self.loc.shape}")

    def log_prob(self, value):
        value = value.numpy() if hasattr(value, 'numpy') else np.array(value, dtype=np.float32)

        current_loc = self.loc
        current_scale = self.scale
        
        if current_loc.ndim == 1 and value.ndim == 2 and value.shape[-1] == current_loc.shape[0]:
            current_loc = current_loc[np.newaxis, :] 
            current_scale = current_scale[np.newaxis, :] 
        elif current_loc.ndim == 2 and current_loc.shape[0] == 1 and value.ndim == 1 and value.shape[0] == current_loc.shape[-1]:
             value = value[np.newaxis, :]

        term1 = -0.5 * np.log(2 * np.pi * current_scale**2)
        term2 = -0.5 * ((value - current_loc) / current_scale)**2

        return np.sum(term1 + term2, axis=-1)
    def entropy(self):
        entropy = np.sum(0.5 * np.log(2*np.pi*np.e*self.scale**2), axis=-1)
        return entropy

    def rsample(self, sample_shape=()):
        eps_shape = sample_shape + self.batch_shape + (self.event_shape,)
        self.noise = np.random.randn(*eps_shape).astype(np.float32)

        current_loc = self.loc
        current_scale = self.scale
        if self.loc.ndim == 1 and self.noise.ndim > 1 and len(self.noise.shape) > len(self.loc.shape):
            current_loc = self.loc[np.newaxis, :]
            current_scale = self.scale[np.newaxis, :]

        sample = current_loc + current_scale * self.noise
        return sample
    
class ReplayBuffer:
    """Class for the Replay Buffer

    This class represents the replay buffer used in algorithms such as SAC

    Attributes:
        buffer_size (int): Size of the replay buffer
        observation_space (gymnasium.spaces.Space): Observation space
        action_space (gymnasium.spaces.Space): Action space
        device (Any): Device (not used for now)
    """
    def __init__(
            self, 
            buffer_size, 
            observation_space, 
            action_space, 
            device
        ):

            self.buffer_size       = buffer_size
            self.observation_space = observation_space
            self.action_space      = action_space
            self.device            = device

            self.obs_dim = observation_space.shape
            self.act_dim = action_space.shape

            self.observations      = np.zeros((self.buffer_size, *self.obs_dim), dtype=observation_space.dtype)
            self.next_observations = np.zeros((self.buffer_size, *self.obs_dim), dtype=observation_space.dtype)
            self.actions           = np.zeros((self.buffer_size, *self.act_dim), dtype=action_space.dtype)
            self.rewards           = np.zeros((self.buffer_size), dtype=np.float32)
            self.dones             = np.zeros((self.buffer_size))

            self.pos  = 0
            self.full = False

    def add(self,
            obs,
            next_obs,
            action,
            reward,
            done,
            info
        ):

        self.observations[self.pos]      = np.array(obs)
        self.next_observations[self.pos] = np.array(next_obs)
        self.actions[self.pos]           = np.array(action)
        self.rewards[self.pos]           = np.array(reward)
        self.dones[self.pos]             = np.array(done)

        self.pos += 1
        if self.pos == self.buffer_size:
            self.full = True
            print("Buffer is full !")
            self.pos = 0

    def sample(self, batch_size):
        upper_bound = self.buffer_size if self.full else self.pos
        batch_inds = np.random.randint(0, upper_bound, size=batch_size)
        
        return (
            np.array(self.observations[batch_inds]),
            np.array(self.next_observations[batch_inds]),
            np.array(self.actions[batch_inds]),
            np.array(self.rewards[batch_inds]),
            np.array(self.dones[batch_inds])
        )
    def sample_last(self, batch_size):
        if self.pos + batch_size <= self.buffer_size:
            batch_inds = np.arange(self.pos, self.pos + batch_size)
        else:
            batch_inds = np.concatenate([np.arange(self.pos, self.buffer_size), np.arange((self.pos + batch_size) % self.buffer_size)])           

        return (
            np.array(self.observations[batch_inds]),
            np.array(self.next_observations[batch_inds]),
            np.array(self.actions[batch_inds]),
            np.array(self.rewards[batch_inds]),
            np.array(self.dones[batch_inds])
        )
    def __len__(self):
        return self.buffer_size if self.full else self.pos

LOGSTD_MAX = 2
LOGSTD_MIN = -5
class SAC:
    """ SAC class we will use

    This class implements the SAC algorithm using Aidge

    Attributes:
        actor_path (str): path to the onnx model for the actor
        critic_path (str): path to the onnx model for the critic

        num_inputs (int): observation space dimmension
        num_outputs (int): action space dimmension

        args: hyperparameters of the model

        actor (aidge_core.GraphView): GraphView representation for the actor network
        logstd (aidge_core.Node): Singular Node for the logstd value of actor network
        q1_network (aidge_core.GraphView): GraphView representation for the Q1 network
        q2_network (aidge_core.GraphView): GraphView representation for the Q2 network
        q1_target (aidge_core.GraphView) : GraphView representation for the Q1 target network
        q2_target (aidge_core.GraphView) : GraphView representation for the Q2 target network

        actor_scheduler (aidge_core.Scheduler): Scheduler for the actor network
        q1_scheduler (aidge_core.Scheduler): Scheduler for the Q1 network
        q2_scheduler (aidge_core.Scheduler): Scheduler for the Q2 network
        q1_target_scheduler (aidge_core.Scheduler): Scheduler for the Q1 target network
        q1_target_scheduler (aidge_core.Scheduler): Scheduler for the Q2 target network

        actor_optim (aidge_learning.Optimizer): Optimizer for the actor network
        q1_optim (aidge_learning.Optimizer): Optimizer for the Q1 network
        q2_optim (aidge_learning.Optimizer): Optimizer for the Q2 network

        logger (dict): Dictionary for logging results
        csv_writer (writer): Writer for results onto a csv file
    """

    def __init__(self, actor_path, critic_path, obs_dim, act_dim, env, args):
        """
            Initializes the SAC model, including hyperparameters.

            Parameters:
                actor_path   - path to a pre-trained actor .onnx (or None)
                critic_path  - path to a pre-trained critic .onnx (or None)
                env          - the Gym environment to train on
                obs_dim   - observation space dimension
                act_dim  - action space dimension
                args         - argparse.Namespace with all hyperparameters
            Returns:
                None
        """
        
        assert(type(env.observation_space) == gym.spaces.Box)
        assert(type(env.action_space) == gym.spaces.Box)

        self._init_hyperparameters(args)
        
         # Initialize actor and critic networks
        if actor_path != None and critic_path != None:
            self.actor = aidge_onnx.load_onnx(actor_path)
            print("--------Loaded actor model--------", flush=True)
            self.q1_network = aidge_onnx.load_onnx(critic_path)
            self.q2_network = aidge_onnx.load_onnx(critic_path)
            self.q1_target  = aidge_onnx.load_onnx(critic_path)
            self.q2_target  = aidge_onnx.load_onnx(critic_path)
            print("--------Loaded both Q network models--------", flush=True)
        else:
            self.actor = aidge_core.sequential([
                aidge_core.FC(in_channels=obs_dim, out_channels=args.hidden_size, name="actor_fc1"),
                aidge_core.ReLU(),
                aidge_core.FC(in_channels=args.hidden_size, out_channels=args.hidden_size, name="actor_fc2"),
                aidge_core.ReLU(),
                aidge_core.FC(in_channels=args.hidden_size, out_channels=act_dim, name="actor_fc3")
            ])
            self.q1_network = aidge_core.sequential([
                aidge_core.FC(in_channels=(obs_dim + act_dim), out_channels=args.hidden_size, name="q1_fc1"),
                aidge_core.ReLU(),
                aidge_core.FC(in_channels=args.hidden_size, out_channels=args.hidden_size, name="q1_fc2"),
                aidge_core.ReLU(),
                aidge_core.FC(in_channels=args.hidden_size, out_channels=1, name="q1_fc3")
            ])
            self.q2_network = aidge_core.sequential([
                aidge_core.FC(in_channels=(obs_dim + act_dim), out_channels=args.hidden_size, name="q2_fc1"),
                aidge_core.ReLU(),
                aidge_core.FC(in_channels=args.hidden_size, out_channels=args.hidden_size, name="q2_fc2"),
                aidge_core.ReLU(),
                aidge_core.FC(in_channels=args.hidden_size, out_channels=1, name="q2_fc3")
            ])
            self.q1_target = aidge_core.sequential([
                aidge_core.FC(in_channels=(obs_dim + act_dim), out_channels=args.hidden_size, name="q1_fc1"),
                aidge_core.ReLU(),
                aidge_core.FC(in_channels=args.hidden_size, out_channels=args.hidden_size, name="q1_fc2"),
                aidge_core.ReLU(),
                aidge_core.FC(in_channels=args.hidden_size, out_channels=1, name="q1_fc3")
            ])
            self.q2_target = aidge_core.sequential([
                aidge_core.FC(in_channels=(obs_dim + act_dim), out_channels=args.hidden_size, name="q2_fc1"),
                aidge_core.ReLU(),
                aidge_core.FC(in_channels=args.hidden_size, out_channels=args.hidden_size, name="q2_fc2"),
                aidge_core.ReLU(),
                aidge_core.FC(in_channels=args.hidden_size, out_channels=1, name="q2_fc3")
            ])

        logstd_init = np.full(shape=(act_dim,), fill_value=-0.5, dtype=np.float32)
        self.logstd = aidge_core.Producer(Tensor(logstd_init))

        self.actor.set_backend(BACKEND)
        self.actor.set_datatype(aidge_core.dtype.float32)
        self.q1_network.set_backend(BACKEND)
        self.q1_network.set_datatype(aidge_core.dtype.float32)
        self.q2_network.set_backend(BACKEND)
        self.q2_network.set_datatype(aidge_core.dtype.float32)
        self.q1_target.set_backend(BACKEND)
        self.q1_target.set_datatype(aidge_core.dtype.float32)
        self.q2_target.set_backend(BACKEND)
        self.q2_target.set_datatype(aidge_core.dtype.float32)

        for model in [self.actor, self.q1_network, self.q2_network, self.q1_target, self.q2_target]:
            for node in model.get_nodes():
                if node.type() == "Producer":
                    prod_op = node.get_operator()
                    value = prod_op.get_output(0)
                    tuple_out = node.output(0)[0]
                    if tuple_out[0].type() == "FC" and tuple_out[1]==1:
                        # FC weight
                        aidge_core.xavier_uniform_filler(value)
                    elif tuple_out[0].type() == "FC" and tuple_out[1]==2:
                        # FC bias
                        aidge_core.constant_filler(value, 0)
                    else:
                        pass

        self.actor_scheduler     = aidge_core.SequentialScheduler(self.actor)
        self.q1_scheduler        = aidge_core.SequentialScheduler(self.q1_network)
        self.q2_scheduler        = aidge_core.SequentialScheduler(self.q2_network)
        self.q1_target_scheduler = aidge_core.SequentialScheduler(self.q1_target)
        self.q2_target_scheduler = aidge_core.SequentialScheduler(self.q2_target)

        self.actor_optim = aidge_learning.Adam()
        self.q1_optim    = aidge_learning.Adam()
        self.q2_optim    = aidge_learning.Adam()

        actor_lr = aidge_learning.constant_lr(self.policy_lr)
        q_lr     = aidge_learning.constant_lr(self.q_lr)

        self.actor_optim.set_learning_rate_scheduler(actor_lr)
        self.q1_optim.set_learning_rate_scheduler(q_lr)
        self.q2_optim.set_learning_rate_scheduler(q_lr)

        self.actor_optim.set_parameters(self.get_learnable_parameters(network="actor"))
        self.q1_optim.set_parameters(self.get_learnable_parameters(network="q1"))
        self.q2_optim.set_parameters(self.get_learnable_parameters(network="q2"))

        # Freezing the graphs for batch processing
        q_input_dim = env.observation_space.shape[0] + env.action_space.shape[0]
        batch_dim = [[self.batch_size, q_input_dim]]
        self.q1_network.forward_dims(batch_dim)
        self.q2_network.forward_dims(batch_dim)
        self.q1_target.forward_dims(batch_dim)
        self.q2_target.forward_dims(batch_dim)

        self.actor.forward_dims([[self.batch_size, env.observation_space.shape[0]]])

        self.logger = {
            'delta_t': time.time_ns(),
            'walltime_start': time.time(),
            'global_step': 0,
            'epoch': 0,
            'actor_losses': [],
            'qf1_value': [],
            'qf2_value': [],
            'qf1_loss': [],
            'qf2_loss': [],
            'ep_ret': [],
            'ep_len': [],
        }

        timestamp = datetime.now().strftime("%Y%m%d_%Hh%M")
        log_filename = f"{args.exp_name}__{args.gym_id}__seed{args.seed}__{timestamp}.csv"
        log_dir      = "logcsv/aidge"
        os.makedirs(log_dir, exist_ok=True)
        log_path     = os.path.join(log_dir, log_filename)

        self.log_file = open(log_path, 'w', newline='')
        self.csv_writer = csv.writer(self.log_file)
        self.csv_writer.writerow([
            'iteration',
            'walltime',
            'timesteps_so_far',
            'learning_rate',
            'avg_episodic_return',
            'avg_episodic_length',
            'actor_loss',
            'qf1_value',
            'qf2_value',
            'qf1_loss',
            'qf2_loss',
            'SPS'
        ])
        self.log_file.flush()

        self.episodic_returns = []
        self.episodic_lengths = []

    def _init_hyperparameters(self, args):
        """Map argparse.Namespace fields to self.* hyperparameter attributes."""
        self.total_timesteps          = args.total_timesteps
        self.buffer_size              = args.buffer_size
        self.gamma                    = args.gamma
        self.tau                      = args.tau
        self.batch_size               = args.batch_size
        self.learning_starts          = args.learning_starts
        self.hidden_size              = args.hidden_size
        self.policy_lr                = args.policy_lr
        self.q_lr                     = args.q_lr
        self.policy_frequency         = args.policy_frequency
        self.target_network_frequency = args.target_network_frequency
        self.alpha                    = args.alpha
        self.save_onnx_freq           = args.save_onnx_freq
    
    def get_learnable_parameters(self, network="actor"):
        """ Gets learnable parameters from the newtorks
        
        Args:
            actor (bool): If true gets the parameters for the actor network, else gets the parameters for the q networks
        Returns:
            learnable_params (list[aidge_core.aidge_core.Node]): List of the learnable parameters
        """
        if network=="actor":
            learnable_params = []
            learnable_params.extend(list(aidge_core.producers(self.actor)))
            learnable_params.append(self.logstd)
        elif network=="q1":
            learnable_params = list(aidge_core.producers(self.q1_network))
        elif network=="q2":
            learnable_params = list(aidge_core.producers(self.q2_network))
        return learnable_params
    
    def get_action(self, b_obs, act_scale, act_bias):
        """
            Queries an action from the actor network

            Parameters:
                obs (np.ndarray) - the observation at the current timestep
                act_scale (float) - Size of the action space
                act_bias (float) - Center of the action space
            Return:
                action (np.ndarray) - the action to take
                log_prob (float) - the log probability of the selected action in the distribution
                std (float) - Standard deviation of the action distribution
                logstd_np (float) - LogStandard deviation of the action distribution
        """

        def _raw_logstd_to_std(logstd):
            tanh_logstd = np.tanh(logstd)
            tanh_logstd = LOGSTD_MIN + 0.5*(LOGSTD_MAX - LOGSTD_MIN)*(tanh_logstd + 1)
            return np.exp(tanh_logstd)
        
        # Query the actor network for a mean action
        b_obs = aidge_core.Tensor(b_obs)
        self.actor_scheduler.forward(data=[b_obs])
        mean_aidge = list(self.actor.get_output_nodes())[0].get_operator().get_output(0)
        mean = np.array(mean_aidge)

        logstd_aidge = self.logstd.get_operator().get_output(0)
        logstd_np = np.array(logstd_aidge)
        std = _raw_logstd_to_std(logstd=logstd_np)
        std = std.reshape(1,-1)
        dist = Normal(mean, std)
        
        action_raw = dist.rsample()
        action_flattened = np.tanh(action_raw)                                      # Reparametrization trick
        action = action_flattened * act_scale + act_bias
        log_prob = dist.log_prob(action_raw)
        log_prob -= np.log(act_scale * (1 - action**2) + 1e-6).sum(axis=1)
        log_prob = log_prob.item()
        tanh_mean = np.tanh(mean) * act_scale + act_bias

        self.noise = dist.noise
        self.mean_for_grad   = mean_aidge
        self.logstd_for_grad = self.logstd.get_operator().get_output(0)
        
        return action, log_prob, std, logstd_np

    def get_qvalue(self, batch_obs, batch_acts, network=1):
        """
            Estimate the Qvalues of the batch using the selected Q network

            Parameters:
                batch_obs (np.ndarray) - the observations from the most recently collected batch as a tensor.
                            Shape: (number of timesteps in batch, dimension of observation)
                batch_acts (np.ndarray) - the actions from the most recently collected batch as a tensor.
                            Shape: (number of timesteps in batch, dimension of action)
                network (Any): Which Q network to take

            Return:
                batch_qvalues (list[aidge_core.Tensor]) - Estimated Qvalues for the batch
        """
        
        batch_inputs = Tensor(np.concatenate([batch_obs, batch_acts], axis=-1))
        if network==1:
            self.q1_scheduler.forward(data=[batch_inputs])
            batch_qvalues = list(self.q1_network.get_output_nodes())[0].get_operator().get_output(0)
            # batch_qvalues = np.array(batch_qvalues).flatten().item()
            return batch_qvalues
        
        elif network==2:
            self.q2_scheduler.forward(data=[batch_inputs])
            batch_qvalues = list(self.q2_network.get_output_nodes())[0].get_operator().get_output(0)
            self.batch_q2values_for_grad = batch_qvalues
            # batch_qvalues = np.array(batch_qvalues).flatten().item()
            return batch_qvalues
        
        elif network=="target1":
            self.q1_target_scheduler.forward(data=[batch_inputs])
            batch_qvalues = list(self.q1_target.get_output_nodes())[0].get_operator().get_output(0)
            # batch_qvalues = np.array(batch_qvalues).flatten().item()
            return batch_qvalues
        
        elif network=="target2":
            self.q2_target_scheduler.forward(data=[batch_inputs])
            batch_qvalues = list(self.q2_target.get_output_nodes())[0].get_operator().get_output(0)
            # batch_qvalues = np.array(batch_qvalues).flatten().item()
            return batch_qvalues

    def _weight_producers_by_name(self, model):
        result = {}
        for node in model.get_nodes():
            if node.type() == "Producer":
                tuple_out = node.output(0)[0]
                if tuple_out[0].type() == "FC":
                    result[node.name()] = node
        return result

    def soft_update(self, source_model, target_model):
        """Triggers the soft update of the Q networks"""
        src_map = self._weight_producers_by_name(source_model)
        tgt_map = self._weight_producers_by_name(target_model)
        assert src_map.keys() == tgt_map.keys(), (src_map.keys(), tgt_map.keys())

        for name in src_map:
            src_array = np.array(src_map[name].get_operator().get_raw_output(0), copy=False)
            tgt_array = np.array(tgt_map[name].get_operator().get_raw_output(0), copy=False)
            assert src_array.shape == tgt_array.shape
            tgt_array[:] = self.tau * src_array + (1 - self.tau) * tgt_array

    def train(self):
        """Trains the model"""

        print(f"Learning... Running {self.learning_starts} steps for building replay buffer,")
        print(f"Batch of size {self.batch_size} for a total of {self.total_timesteps} steps")

        # Start the game
        obs, _ = env.reset()
        act_scale = (env.action_space.high - env.action_space.low) / 2.0
        act_bias  = (env.action_space.high + env.action_space.low) / 2.0
        act_dim = env.action_space.shape[0]

        self.logger['global_step'] = 0
        for timesteps_so_far in tqdm(range(self.total_timesteps)):
            self.logger['global_step'] += 1

            if timesteps_so_far <= self.learning_starts:
                action = np.array(env.action_space.sample())
            else:
                # Process the actions as batch directly will give batch_action
                action, _, _ , _ = self.get_action(obs, act_scale, act_bias)
                action = action.reshape(-1)

            # Can do this in a loop of length batch_size for populating the replay buffer
            next_obs, reward, terminated, truncated, info = env.step(action)
            # done = np.logical_or(terminated, truncated)
            done = terminated

            if done:
                if "episode" in info:
                    ep_ret = info["episode"]["r"]
                    ep_len = info["episode"]["l"]
                    
                    print(f"global_step={timesteps_so_far}, episodic_ret={ep_ret}")
                    print(f"global_step={timesteps_so_far}, episodic_len={ep_len}")
                    
                    self.logger['ep_ret'].append(float(ep_ret))
                    self.logger['ep_len'].append(int(ep_len))
                
                real_next_obs = next_obs.copy()
                rb.add(obs, real_next_obs, action, reward, done, info)
                obs, _ = env.reset()

            else:
                real_next_obs = next_obs.copy()
                rb.add(obs, real_next_obs, action, reward, done, info)
                obs = next_obs

            if timesteps_so_far > self.learning_starts:
                (b_obs,
                 b_next_obs,
                 b_actions,
                 b_rewards,
                 b_dones) = rb.sample(self.batch_size)
                
                b_next_state_actions  = np.zeros((self.batch_size, act_dim), dtype=env.action_space.dtype)
                b_next_state_logprobs = np.zeros((self.batch_size), dtype=np.float32)
                b_q1_target = np.zeros((self.batch_size), dtype=np.float32)
                b_q2_target = np.zeros((self.batch_size), dtype=np.float32)
                b_q1_values = np.zeros((self.batch_size), dtype=np.float32)
                b_q2_values = np.zeros((self.batch_size), dtype=np.float32)

                self.q1_optim.reset_grad()
                self.q2_optim.reset_grad()

                for b_pos in range(self.batch_size):
                    b_next_state_actions[b_pos], b_next_state_logprobs[b_pos], _, _ = self.get_action(b_next_obs[b_pos], act_scale, act_bias)
                    
                q1_target = self.get_qvalue(b_next_obs, b_next_state_actions, network="target1")
                q2_target = self.get_qvalue(b_next_obs, b_next_state_actions, network="target2")

                target = b_rewards[b_pos] + (1 - b_dones[b_pos]) * self.gamma * (
                    np.minimum(q1_target, q2_target) - self.alpha * b_next_state_logprobs[b_pos]) 
                
                b_q1_target = np.array(q1_target).squeeze()
                b_q2_target = np.array(q2_target).squeeze()

                q1_pred = self.get_qvalue(b_obs, b_actions, network=1)
                q2_pred = self.get_qvalue(b_obs, b_actions, network=2)

                grad_q1 = np.array([2.0 * (q1_pred - target) / self.batch_size], dtype=np.float32)
                grad_q2 = np.array([2.0 * (q2_pred - target) / self.batch_size], dtype=np.float32)

                grad_q1 = grad_q1.reshape(-1, 1)
                grad_q2 = grad_q2.reshape(-1, 1)

                q1_node = list(self.q1_network.get_output_nodes())[0].get_operator().get_output(0)
                q1_node.grad = Tensor(grad_q1)

                q2_node = list(self.q2_network.get_output_nodes())[0].get_operator().get_output(0)
                q2_node.grad = Tensor(grad_q2)

                self.q1_scheduler.backward()
                self.q2_scheduler.backward()

                b_q1_values = np.array(q1_pred).squeeze()
                b_q2_values = np.array(q2_pred).squeeze()

                min_qf_next_target = np.minimum(b_q1_target, b_q2_target) - self.alpha * b_next_state_logprobs
                next_q_value = b_rewards + (1 - b_dones) * self.gamma * min_qf_next_target

                b_q1_values  = b_q1_values.reshape(-1, 1)
                b_q2_values  = b_q2_values.reshape(-1, 1)
                next_q_value = np.array(next_q_value).reshape(-1, 1)

                qf1_loss = np.array([(b_q1_values - next_q_value)**2]).mean()
                qf2_loss = np.array([(b_q2_values - next_q_value)**2]).mean()

                print(f"Q1 loss: {np.array(qf1_loss)}")
                print(f"Q2 loss: {np.array(qf2_loss)}")

                self.q1_optim.update()
                self.q2_optim.update()

                self.logger['qf1_loss'].append(np.array(qf1_loss))
                self.logger['qf2_loss'].append(np.array(qf2_loss))

                self.logger['qf1_value'].append(np.array(b_q1_values))
                self.logger['qf2_value'].append(np.array(b_q2_values))

                if timesteps_so_far % self.policy_frequency == 0:
                    print("lets update the policy")
                    for _ in range(self.policy_frequency):
                        self.actor_optim.reset_grad()
                        
                        actions_fresh   = np.zeros((self.batch_size, act_dim), dtype=env.action_space.dtype)
                        logprobs_fresh  = np.zeros((self.batch_size), dtype=np.float32)
                        logstd_fresh    = np.zeros((self.batch_size, act_dim), dtype=np.float32)
                        noise_fresh     = np.zeros((self.batch_size, act_dim), dtype=np.float32)
                        q1_values_fresh = np.zeros((self.batch_size), dtype=np.float32)
                        q2_values_fresh = np.zeros((self.batch_size), dtype=np.float32)
                        q1_grads_wrt_a  = np.zeros((self.batch_size, act_dim), dtype=np.float32)
                        q2_grads_wrt_a  = np.zeros((self.batch_size, act_dim), dtype=np.float32)
                        actor_loss      = np.zeros((self.batch_size), dtype=np.float32)
                        
                        for b_pos in range(self.batch_size):
                            actions_fresh[b_pos], logprobs_fresh[b_pos], last_std, logstd_fresh[b_pos] = self.get_action(b_obs[b_pos], act_scale, act_bias)     # Fresh samplig of the action
                            noise_fresh[b_pos] = self.noise

                        q1_fresh = self.get_qvalue(b_obs, actions_fresh, network=1)
                        q2_fresh = self.get_qvalue(b_obs, actions_fresh, network=2)
                        q1_values_fresh = np.array(q1_fresh).squeeze()
                        q2_values_fresh = np.array(q2_fresh).squeeze()

                        # For computing the gradient of the actor
                        # TODO ? Put this in a function ?
                        self.q1_optim.reset_grad()
                        self.q2_optim.reset_grad()

                        q1_inputs = list(self.q1_network.get_input_nodes())[0].get_operator().get_input(0)
                        q2_inputs = list(self.q2_network.get_input_nodes())[0].get_operator().get_input(0)

                        pred_q1 = list(self.q1_network.get_output_nodes())[0].get_operator().get_output(0)
                        pred_q2 = list(self.q2_network.get_output_nodes())[0].get_operator().get_output(0)
                        
                        pred_q1.grad = Tensor(np.ones((self.batch_size, 1)))
                        pred_q2.grad = Tensor(np.ones((self.batch_size, 1)))

                        self.q1_scheduler.backward()
                        self.q2_scheduler.backward()

                        grad_q1_wrt_a = np.array(q1_inputs.grad)[:, obs_dim:]
                        grad_q2_wrt_a = np.array(q2_inputs.grad)[:, obs_dim:]
                        q1_grads_wrt_a = grad_q1_wrt_a
                        q2_grads_wrt_a = grad_q2_wrt_a

                        min_q_values_fresh = np.minimum(q1_values_fresh, q2_values_fresh)
                        actor_loss = ((self.alpha * logprobs_fresh) - min_q_values_fresh)

                        # TODO: improve readibility
                        
                        grad_minq_wrt_a = np.where((q1_values_fresh < q2_values_fresh).reshape(-1, 1), grad_q1_wrt_a, grad_q2_wrt_a)
                        # grad_minq_wrt_a = grad_q1_wrt_a if q1_values_fresh < q2_values_fresh else grad_q2_wrt_a

                        grad_q_wrt_u = grad_minq_wrt_a * (1 - actions_fresh**2)

                        grad_actorloss_wrt_mean = 2*self.alpha*actions_fresh - grad_q_wrt_u
                        grad_actorloss_wrt_mean = np.mean(grad_actorloss_wrt_mean, axis=0).reshape(1, -1)

                        k = 0.5 * (LOGSTD_MAX - LOGSTD_MIN)
                        squash_deriv = 1 - np.tanh(logstd_fresh) ** 2
                        grad_wrt_std = (-self.alpha / last_std
                                        + 2 * self.alpha * actions_fresh * noise_fresh
                                        - grad_q_wrt_u * noise_fresh)
                        grad_actorloss_wrt_logstd = grad_wrt_std * last_std * k * squash_deriv
                        grad_actorloss_wrt_logstd = np.mean(grad_actorloss_wrt_logstd, axis=0)

                        self.mean_for_grad.grad = Tensor(grad_actorloss_wrt_mean)
                        self.logstd_for_grad.grad = Tensor(grad_actorloss_wrt_logstd)
                        
                        self.actor_scheduler.backward()
                        
                        self.actor_optim.update()
                        
                        self.logger['actor_losses'].append(actor_loss)
                        print(f"Avg Actor loss: {actor_loss.mean()}")
                        print(f"Entropy: {logprobs_fresh.mean()}")

                        # TODO: alpha autotune ?

                if timesteps_so_far % self.target_network_frequency == 0:
                    self.soft_update(self.q1_network, self.q1_target)
                    self.soft_update(self.q2_network, self.q2_target)
                    print("Update of target network done")
                
                if timesteps_so_far % 10 == 0:
                    self._log_summary()
                
                if timesteps_so_far % self.save_onnx_freq:
                    print(20*"=" + "Saving models as onnx" + 20*"=")
                    aidge_onnx.export_onnx(self.actor, path_to_save="./models/sac/Actor_sac.onnx")
        print(20*"=" + "Training done" + 20*"=")
            
    
    def _log_summary(self):
        
        # Retrieve data from the logger
        global_step    = self.logger['global_step']
        epoch          = self.logger['epoch']
        avg_actor_loss = np.mean([losses for losses in self.logger['actor_losses']])
        avg_q1_loss    = np.mean([losses for losses in self.logger['qf1_loss']])
        avg_q2_loss    = np.mean([losses for losses in self.logger['qf2_loss']])
        avg_q1_val     = np.mean([val for val in self.logger['qf1_value']])
        avg_q2_val     = np.mean([val for val in self.logger['qf2_value']])

        # Print data to csv file
        avg_ep_return = np.mean(self.logger['ep_ret']) if self.logger['ep_ret'] else ""
        avg_ep_length = np.mean(self.logger['ep_len']) if self.logger['ep_len'] else ""
        self.csv_writer.writerow([
            epoch,
            time.time() - self.logger['walltime_start'],
            global_step,
            self.policy_lr,
            avg_ep_return,
            avg_ep_length,
            avg_actor_loss,
            avg_q1_val,
            avg_q2_val,
            avg_q1_loss,
            avg_q2_loss,
            global_step / (time.time() - self.logger['walltime_start'])
        ])

        # Reset batch specific logging data
        self.logger['actor_losses'] = []
        self.logger['qf1_loss']     = []
        self.logger['qf2_loss']     = []
        self.logger['qf1_value']    = []
        self.logger['qf2_value']    = []
        self.logger['ep_ret']       = []
        self.logger['ep_len']       = []

if __name__ == "__main__":

    args = tyro.cli(SACArgs)
    run_name = f"{args.gym_id}__{args.exp_name}__{args.seed}__{int(time.time())}"

    random.seed(args.seed)
    np.random.seed(args.seed)

    env = gym.make(args.gym_id, render_mode="rgb_array", max_episode_steps=500)
    env = gym.wrappers.RecordEpisodeStatistics(env)
    if args.capture_video:
        env = gym.wrappers.RecordVideo(env, f"results/videos/{run_name}")

    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]

    rb = ReplayBuffer(
        args.buffer_size,
        env.observation_space,
        env.action_space,
        device=BACKEND
    )

    model = SAC(
        actor_path=None,
        critic_path=None,
        obs_dim=obs_dim,
        act_dim=act_dim,
        env=env,
        args=args
    )
    print(50*'#')
    start_time = time.time()

    model.train()

    env.close()

    # plot_results(model.log_file.name)
    print(model.log_file.name)
    model.log_file.close()