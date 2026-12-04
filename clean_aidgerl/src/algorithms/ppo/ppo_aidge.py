"""
ppo_aidge.py
-----------

Aidge PPO module, contains the whole training loop for PPO.
Public entry point:
      main() Triggers the training of the model

Documentation for the algorithm can be found at: https://spinningup.openai.com/en/latest/algorithms/ppo.html
Original paper from Schulman & al: https://arxiv.org/abs/1707.06347
    
CLI usage
---------
  Single run example:
  python src/algorithms/ppo/ppo_aidge.py --gym_id LunarLanderContinuous-v3 --total-timesteps 1000000

"""
import gymnasium as gym
import numpy as np
import aidge_core
import aidge_learning
import aidge_onnx

import os
import csv
import time
from datetime import datetime
import random
from datetime import datetime

from dataclasses import dataclass
import tyro

@dataclass
class PPOArgs:
    """PPO training configuration"""

    # Experiment
    exp_name: str = os.path.splitext(os.path.basename(__file__))[0]
    """name of the experiment"""
    gym_id: str = "LunarLanderContinuous-v3"
    """Gym environment id"""
    seed: int = 1
    """random seed"""
    total_timesteps: int = 300_000
    """total number of training timesteps"""
    capture_video: bool = False
    """record video to videos/ folder"""
    logcsv: bool = True
    """write CSV logs"""
    save_freq: int = 10
    """frequency of model saving"""

    # Algorithm args
    hidden_size: int = 64
    """hidden layer size for actor/critic"""
    learning_rate: float = 3e-4
    """optimizer learning rate"""
    anneal_lr: bool = False
    """Whether to anneal the learning rate or not"""
    num_steps: int = 4800
    """timesteps per batch rollout"""
    ep_steps: int = 1000
    """max timesteps per episode"""
    update_epochs: int = 5
    """PPO update epochs per iteration"""
    num_minibatches: int = 64
    """number of minibatches"""
    gamma: float = 0.999
    """discount factor"""
    gae_lambda: float = 0.99
    """GAE lambda"""
    clip_coef: float = 0.2
    """PPO clipping coefficient"""
    ent_coef: float = 0.03
    """entropy bonus coefficient"""
    target_kl: float = 0.03
    """KL divergence early-stop threshold"""
    clip_vloss: bool = True
    """Clips the value function loss"""
    render: bool = False
    """render environment during training"""
    render_every_i: int = 10
    """render every N iterations"""

def parse_args() -> PPOArgs:
    return tyro.cli(PPOArgs)

BACKEND = "cpu"
if BACKEND == "cpu":
    import aidge_backend_cpu
else:
    import aidge_backend_cuda

def Tensor(array, dtype=aidge_core.dtype.float32, backend="cpu"):
    Tensor = aidge_core.Tensor(array)
    Tensor.set_backend(backend)
    Tensor.set_datatype(dtype)
    return Tensor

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
        """ Calculates the logprobability for the given value

        Args:
            value (numpy.ndarray): the value to calculate from

        Returns:
            numpy.ndarray: The logprobability of the the value
        """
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
        """ Calculates the entropy of the distribution

        Returns:
            numpy.ndarray: The entropy of the distribution
        """
        entropy = np.sum(0.5 * np.log(2*np.pi*np.e*self.scale**2), axis=-1)
        return entropy

    def rsample(self, sample_shape=()):
        """ Sample a value from the distribution

        Args:
            tuple[int, ...]:  The shape of the sample
        
        Returns:
            np.ndarray: A random sample from the distribution
        """
        noise_shape = sample_shape + self.batch_shape + (self.event_shape,)
        noise = np.random.randn(*noise_shape).astype(np.float32)

        current_loc = self.loc
        current_scale = self.scale
        if self.loc.ndim == 1 and noise.ndim > 1 and len(noise.shape) > len(self.loc.shape):
            current_loc = self.loc[np.newaxis, :]
            current_scale = self.scale[np.newaxis, :]

        sample = current_loc + current_scale * noise
        return sample

class PPO:
    """Class for the PPO model

    This class implements the PPO algorithm using Aidge

    Attributes:
        actor_path (str): path to the onnx model for the actor
        critic_path (str): path to the onnx model for the critic

        num_inputs (int): observation space dimmension
        num_outputs (int): action space dimmension

        args: hyperparameters of the model

        actor (aidge_core.GraphView): GraphView representation for the actor network
        critic (aidge_core.GraphView): GraphView representation for the critic network
        logstd (aidge_core.Node): Singular Node for the logstd value of actor network

        actor_scheduler (aidge_core.Scheduler): Scheduler for the actor network
        critic_scheduler (aidge_core.Scheduler): Scheduler for the critic network

        actor_optim (aidge_learning.Optimizer): Optimizer for the actor network
        critic_optim (aidge_learning.Optimizer): Optimizer for the critic network

        logger (dict): Dictionary for logging results
        csv_writer (writer): Writer for results onto a csv file
    """
    def __init__(self, actor_path, critic_path, num_inputs, num_outputs, env, args):
        """
            Initializes the PPO model, including hyperparameters.

            Parameters:
                actor_path   - path to a pre-trained actor .onnx (or None)
                critic_path  - path to a pre-trained critic .onnx (or None)
                env          - the Gym environment to train on
                num_inputs   - observation space dimension
                num_outputs  - action space dimension
                args         - argparse.Namespace with all hyperparameters
            Returns:
                None
        """
        assert(type(env.observation_space) == gym.spaces.Box)
        assert(type(env.action_space) == gym.spaces.Box)

        self.args = args
        self._init_hyperparameters(args)

        self.env = env
        self.obs_dim = env.observation_space.shape[0]
        self.act_dim = env.action_space.shape[0]
        
         # Initialize actor and critic networks
        if actor_path != None and critic_path != None:
            self.actor = aidge_onnx.load_onnx(actor_path)
            print("--------Loaded actor model--------", flush=True)
            self.critic = aidge_onnx.load_onnx(critic_path)
            print("--------Loaded critic model--------", flush=True)
        else:
            self.actor = aidge_core.sequential([
                aidge_core.FC(in_channels=num_inputs, out_channels=args.hidden_size),
                aidge_core.Tanh(),
                aidge_core.FC(in_channels=args.hidden_size, out_channels=args.hidden_size),
                aidge_core.Tanh(),
                aidge_core.FC(in_channels=args.hidden_size, out_channels=num_outputs)
                ])
            self.critic = aidge_core.sequential([
                aidge_core.FC(in_channels=num_inputs, out_channels=args.hidden_size),
                aidge_core.Tanh(),
                aidge_core.FC(in_channels=args.hidden_size, out_channels=args.hidden_size),
                aidge_core.Tanh(),
                aidge_core.FC(in_channels=args.hidden_size, out_channels=1)
                ])
            
        self.actor.set_backend(BACKEND)
        self.actor.set_datatype(aidge_core.dtype.float32)
        self.critic.set_backend(BACKEND)
        self.critic.set_datatype(aidge_core.dtype.float32)
        
        logstd_init = np.full(shape=(self.act_dim,), fill_value=-0.5, dtype=np.float32)
        self.logstd = aidge_core.Producer(Tensor(logstd_init))
        for model in [self.actor, self.critic]:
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
        self.actor_scheduler = aidge_core.SequentialScheduler(self.actor) 
        self.critic_scheduler = aidge_core.SequentialScheduler(self.critic)

        # Initialize optimizers for actor and critic
        self.actor_optim = aidge_learning.Adam()
        self.critic_optim = aidge_learning.Adam()

        # TODO refactor lr scheduler
        if self.anneal_lr:
            print("we be annealing the lr")
            self.lr_scheduler = aidge_learning.step_lr(self.lr, self.total_timesteps // 4, self.lr/10.0)
        else:
            self.lr_scheduler = aidge_learning.constant_lr(self.lr)
        
        self.actor_optim.set_learning_rate_scheduler(self.lr_scheduler)
        self.actor_optim.set_parameters(self.get_learnable_parameters())
        self.critic_optim.set_learning_rate_scheduler(self.lr_scheduler)
        self.critic_optim.set_parameters(self.get_learnable_parameters(actor=False))
        
        self.logger = {
            'delta_t': time.time_ns(),
            'walltime_start': time.time(),
            'global_step': 0,
            'epoch': 0,
            'batch_lens': [],
            'batch_rews': [],
            'actor_losses': [],
            'critic_loss': [],
            'avg_approx_kl' : [],
            'explained_var': 0,
            'clipfracs': []
        }

        timestamp    = datetime.now().strftime("%Y%m%d_%Hh%M")
        log_filename = f"{args.exp_name}__{args.gym_id}__seed{args.seed}__{timestamp}.csv"
        log_dir      = "logcsv/aidge"
        os.makedirs(log_dir, exist_ok=True)
        log_path     = os.path.join(log_dir, log_filename)

        self.log_file   = open(log_path, 'w', newline='')
        self.csv_writer = csv.writer(self.log_file)
        self.csv_writer.writerow([
            'iteration',
            'walltime',
            'timesteps_so_far',
            'avg_episodic_length',
            'avg_episodic_return',
            'avg_actor_loss',
            'avg_approx_kl',
            'critic_loss',
            'clipfracs',
            'explained_var',
            'SPS'
        ])
        self.log_file.flush()

    def get_learnable_parameters(self, actor = True):
        """ Gets learnable parameters from the newtorks
        
        Args:
            actor (bool): If true gets the parameters for the actor network, else gets the parameters for the critic

        Returns:
            learnable_params (list[aidge_core.aidge_core.Node]): List of the learnable parameters
        """
        if actor:
            learnable_params = []
            learnable_params.extend(list(aidge_core.producers(self.actor)))
            learnable_params.append(self.logstd)
        else:
            learnable_params = list(aidge_core.producers(self.critic))
        return learnable_params

    def rollout(self):
        """ Rollouts for the episodes

            Args:
                None
            Returns:
                batch_obs (list[gymnasium.spaces.Box]): the observations collected this batch. Shape: (number of timesteps, dimension of observation)
                batch_acts (list[gymnasium.spaces.Box]): the actions collected this batch. Shape: (number of timesteps, dimension of action)
                batch_logprobs (list[np.ndarray]): the log probabilities of each action taken this batch. Shape: (number of timesteps)
                batch_rtgs (list[float]): the Rewards-To-Go of each timestep in this batch. Shape: (number of timesteps)
                batch_lens (list[np.ndarray]): the lengths of each episode this batch. Shape: (number of episodes)
                batch_dones (list[bool]): the signal to indicate if an episode ended Shape : (number of timesteps)
        """
        
        batch_obs = []
        batch_acts = []
        batch_logprobs = []
        batch_rews = []
        batch_lens = []
        batch_vals = []
        batch_dones = []
  
        ep_rews = []
        ep_vals = []
        ep_dones = []
        t = 0
    
        while t < self.timesteps_per_batch:
            ep_rews = [] 
            ep_vals = []
            ep_dones = []
   
            obs, _ = self.env.reset()
            done = False

            for ep_t in range(self.max_timesteps_per_episode):
                if self.render and (self.logger['epoch'] % self.render_every_i == 0) and len(batch_lens) == 0:
                    self.env.render()
                t += 1
                
                batch_obs.append(obs.reshape(self.obs_dim,))

                action, log_prob = self.get_action(obs)
                data_obs = Tensor(obs.reshape(1, obs.shape[0]))
                self.critic_scheduler.forward(data=[data_obs])
                val = list(self.critic.get_output_nodes())[0].get_operator().get_output(0)
            
                obs, rew, terminated, truncated, _ = self.env.step(action)
                log_prob = np.array(log_prob)
                
                done = terminated | truncated
                
                ep_rews.append(rew)
                ep_vals.append(np.array(val).flatten())
                batch_acts.append(action.reshape(self.act_dim,))
                batch_logprobs.append(log_prob)
                ep_dones.append(done)
                if done:
                    break

            batch_lens.append(ep_t + 1)
            batch_rews.append(ep_rews)
            batch_vals.append(ep_vals)
            batch_dones.append(ep_dones)
  
        batch_obs_np = np.array(batch_obs)
        batch_obs = Tensor(batch_obs_np)

        batch_acts_np = np.array(batch_acts)
        batch_acts = Tensor(batch_acts_np)
    
        self.logger['batch_rews'] = batch_rews
        self.logger['batch_lens'] = batch_lens

        return batch_obs, batch_acts, batch_logprobs, batch_rews, batch_lens, batch_vals, batch_dones

    def update_agent(self, total_timesteps):
        """
            Train the actor and critic networks. Here is where the main PPO algorithm resides.
            Args:
                total_timesteps (int) the total number of timesteps to train for
            Return:
                None
        """
        print(f"Learning... Running {self.max_timesteps_per_episode} timesteps per episode, ", end='')
        print(f"{self.timesteps_per_batch} timesteps per batch for a total of {total_timesteps} timesteps")
        global_step = 0 
        epoch = 0 
        while global_step < total_timesteps:
            
            batch_obs, batch_acts, batch_logprobs, batch_rews, batch_lens, batch_vals, batch_dones = self.rollout()

            # Calculate how many timesteps we collected this batch
            global_step += np.sum(batch_lens)
            # Increment the number of iterations
            epoch += 1

            # Logging timesteps so far and iterations so far
            self.logger['global_step'] = global_step
            self.logger['epoch'] = epoch

            # Calculate advantage at k-th iteration
            batch_values_old, _ = self.get_value(batch_obs, batch_acts)
            batch_values_old = np.array(batch_values_old)
            
            batch_logprobs = np.array(batch_logprobs)
   
            advantages = self.compute_gae(batch_rews, batch_vals, batch_dones) #Alg step 4 & 5
            batch_rtgs = advantages + batch_values_old
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-10)
            batch_rtgs = (batch_rtgs - batch_rtgs.mean()) / (batch_rtgs.std() + 1e-10)
            
            clipfracs = []
            for update in range(self.n_updates_per_iteration):   #ALG step 6 & 7
                
                # Compute update ratio
                batch_values, logprobs_new_aidge = self.get_value(batch_obs, batch_acts)
                entropy = np.mean(self.entropy)
                self.actor_optim.reset_grad()
                self.critic_optim.reset_grad()
                logprobs_new = np.array(logprobs_new_aidge).reshape(advantages.shape[0],1)
                ratios = np.exp(logprobs_new - batch_logprobs)
                approx_kl = ((ratios-1)-np.log(ratios + 1e-8)).mean()
                clipfracs += [(np.abs(ratios - 1.0) > self.clip).mean().item()]
                if approx_kl > self.target_kl:
                    break
                
                # Compute Actor Loss
                surr1_np = advantages * ratios 
                surr2_np = advantages * np.clip(ratios, 1 - self.clip, 1 + self.clip) 
                actor_loss = -np.mean(np.minimum(surr1_np, surr2_np)) - self.entropy_coeff*entropy

                # Manually compute actor loss gradients
                mb_size = float(logprobs_new.size)
                grad_surr1_wrt_newlogprobs = advantages * ratios 
                grad_clip_wrt_ratio = np.where(
                    (ratios > (1.0 - self.clip)) & (ratios < (1.0 + self.clip)),
                    1.0, 
                    0.0 
                )
                grad_surr2_wrt_newlogprobs = advantages * grad_clip_wrt_ratio * ratios
                grad_actloss_wrt_newlogprobs = np.where(
                    surr1_np < surr2_np, 
                    grad_surr1_wrt_newlogprobs, 
                    grad_surr2_wrt_newlogprobs)

                grad_actloss_wrt_newlogprobs = -1.0 / mb_size * grad_actloss_wrt_newlogprobs
                
                mean_aidge = list(self.actor.get_output_nodes())[0].get_operator().get_output(0)
                mean_np = np.array(mean_aidge)
                logstd_np = np.array(self.log_std_param_for_grad)
                std_np = np.exp(logstd_np)
                    
                grad_newlogprobs_wrt_mean = (batch_acts- mean_np) / (std_np**2)
                grad_newlogprobs_wrt_logstd = ((batch_acts - mean_np)**2 / (std_np**2)) - 1
                
                grad_loss_wrt_mean = grad_actloss_wrt_newlogprobs * grad_newlogprobs_wrt_mean
                grad_loss_wrt_logstd = np.mean(grad_actloss_wrt_newlogprobs[:, np.newaxis] * grad_newlogprobs_wrt_logstd, axis=0) - self.entropy_coeff

                self.mean_aidge_for_grad.grad = Tensor(grad_loss_wrt_mean)      # NOT PRESENT IN THE DOC
                self.log_std_param_for_grad.grad = Tensor(np.sum(grad_loss_wrt_logstd, axis=0))
                
                # Manually compute Critic loss gradient
                if self.clip_vloss:
                    critic_loss_unclipped = (batch_values - batch_rtgs)**2
                    critic_loss_clipped = batch_values_old + np.clip(
                        batch_values - batch_values_old, -self.clip, self.clip
                    )
                    critic_loss_clipped = (critic_loss_clipped - batch_rtgs)**2

                    critic_loss = np.maximum(critic_loss_unclipped, critic_loss_clipped)
                    critic_loss = 0.5 * critic_loss.mean()
                    
                    is_clipped = np.abs(batch_values - batch_values_old) > self.clip
                    clippedloss_is_larger = critic_loss_unclipped <= critic_loss_clipped
                    mask = np.ones_like(batch_values)
                    mask[is_clipped & clippedloss_is_larger] = 0.0
                    
                    grad_criticloss_wrt_value = mask * (batch_values - batch_rtgs)
                    self.value_for_grad.grad = Tensor(grad_criticloss_wrt_value)
                else:
                    batch_rtgs_aidge = Tensor(batch_rtgs)
                    critic_loss = aidge_learning.loss.MSE(batch_values, batch_rtgs_aidge)
                
                
                self.actor_scheduler.backward()
                self.critic_scheduler.backward()
                
                self.actor_optim.update()
                self.critic_optim.update()
                # Log actor loss
                self.logger['actor_losses'].append(actor_loss)
                self.logger['critic_loss'].append(critic_loss)
                self.logger['avg_approx_kl'].append(approx_kl)
                self.logger['clipfracs'].append(clipfracs)
            # Print a summary of our training so far

            # TODO: unify type transformation
            y_pred, y_true = np.array(batch_values), batch_rtgs
            var_y = np.var(y_true)
            explained_var = np.nan if var_y==0 else 1 - np.var(y_true - y_pred) / var_y
            self.logger['explained_var'] = explained_var
            self._log_summary()

            print("---------Saving models as onnx----------")
            aidge_onnx.export_onnx(self.actor, path_to_save=f"./models/Actor_{self.exp_name}.onxx")
            aidge_onnx.export_onnx(self.critic, path_to_save=f"./models/Critic_{self.exp_name}.onnx")
        print("-------Training done-------", flush=True)


    def compute_gae(self, rewards, values, dones):
        """Compute the generalized avdvantage estimation.

        Args:
            rewards (list[float]): rewards of the episode
            values (list[float]): values for the states of the episod
            dones (list[bool]): termination or truncation signal for the episodes
        
        Returns:
            batch_advantages (np.ndarray[float]): General Advantage Estimation for the batch

        """
        batch_advantages = []
        for ep_rews, ep_vals, ep_dones in zip(rewards, values, dones):
            advantages = []
            last_advantage = 0
            for t in reversed(range(len(ep_rews))):
                if t + 1 < len(ep_rews):
                    delta = ep_rews[t] + self.gamma * ep_vals[t+1] * (1 - ep_dones[t+1]) - ep_vals[t]
                else:
                    delta = ep_rews[t] - ep_vals[t]
                advantage = delta + self.gamma * self.lam * (1-ep_dones[t]) * last_advantage
                last_advantage = advantage
                advantages.insert(0, advantage)
            batch_advantages.extend(advantages)

        return np.array(batch_advantages)
    
    def get_action(self, obs):
        """
            Queries an action from the actor network, should be called from rollout.

            Args:
                obs (np.ndarray) the observation at the current timestep

            Returns:
                action (np.ndarray) the action to take
                log_prob (aidge_core.Tensor) the log probability of the selected action in the distribution
        """
        # Query the actor network for a mean action
        obs = aidge_core.Tensor(obs.reshape(1, -1))
        self.actor_scheduler.forward(data=[obs])
        mean_aidge = list(self.actor.get_output_nodes())[0].get_operator().get_output(0)
        mean = np.array(mean_aidge)

        logstd_aidge = self.logstd.get_operator().get_output(0)
        logstd_np = np.array(logstd_aidge)
        std = np.exp(np.array(logstd_np)).reshape(1,-1)
        dist = Normal(mean, std)

        action = dist.rsample().reshape((self.act_dim,))
        self.entropy = dist.entropy()
        log_prob = dist.log_prob(action)
        
        action_np = np.array(action)
        log_prob_aidge = Tensor(np.array(log_prob)) 
        
        return action_np, log_prob_aidge

    def get_value(self, batch_obs, batch_acts):
        """
            Estimate the values of each observation, and the log probs of
            each action in the most recent batch with the most recent
            iteration of the actor network. Should be called from learn.

            Arguments:
                batch_obs (aidge_core.Tensor) the observations from the most recently collected batch as a tensor.
                            Shape: (number of timesteps in batch, dimension of observation)
                batch_acts (aidge_core.Tensor) the actions from the most recently collected batch as a tensor.
                            Shape: (number of timesteps in batch, dimension of action)

            Returns:
                batch_values (list[aidge_core.Tensor]) - the predicted values of batch_obs
                log_probs (aidge_core.Tensor) the log probabilities of the actions taken in batch_acts given batch_obs
        """
        
        self.critic_scheduler.forward(data=[batch_obs])
        batch_values = list(self.critic.get_output_nodes())[0].get_operator().get_output(0)
        self.actor_scheduler.forward(data=[batch_obs])
        mean_aidge = list(self.actor.get_output_nodes())[0].get_operator().get_output(0)
        
        log_std_aidge_eval = self.logstd.get_operator().get_output(0)
        
        mean = np.array(mean_aidge)
        logstd = np.array(log_std_aidge_eval)
        std = np.exp(logstd)
        std_expand = np.tile(std, (mean.shape[0],1))
        dist = Normal(mean, std_expand)
        
        batch_acts_np = np.array(batch_acts)

        log_probs_np = dist.log_prob(batch_acts_np)
        log_probs = Tensor(log_probs_np)
        
        self.entropy = dist.entropy()
        self.mean_aidge_for_grad = mean_aidge 
        self.log_probs_torch_for_grad = log_probs_np
        self.log_std_param_for_grad = log_std_aidge_eval

        self.value_for_grad = batch_values
        
        return batch_values, log_probs

    def _init_hyperparameters(self, args):
        """Map argparse.Namespace fields to self.* hyperparameter attributes."""
        self.total_timesteps            = args.total_timesteps
        self.timesteps_per_batch        = args.num_steps
        self.max_timesteps_per_episode  = args.ep_steps
        self.n_updates_per_iteration    = args.update_epochs
        self.lr                         = args.learning_rate
        self.anneal_lr                  = args.anneal_lr
        self.gamma                      = args.gamma
        self.lam                        = args.gae_lambda
        self.clip                       = args.clip_coef
        self.entropy_coeff              = args.ent_coef
        self.render                     = args.render
        self.render_every_i             = args.render_every_i
        self.save_freq                  = args.save_freq
        self.seed                       = args.seed
        self.num_minibatches            = args.num_minibatches
        self.target_kl                  = args.target_kl
        self.clip_vloss                 = args.clip_vloss
        self.exp_name                   = args.exp_name

    def _log_summary(self):
        """
            Print to stdout what we've logged so far in the most recent batch.
            Parameters:
                None
            Return:
                None
        """
        delta_t = self.logger['delta_t']
        self.logger['delta_t'] = time.time_ns()
        delta_t = (self.logger['delta_t'] - delta_t) / 1e9
        delta_t = str(round(delta_t, 2))

        global_step = self.logger['global_step']
        epoch = self.logger['epoch']
        avg_ep_lens = np.mean(self.logger['batch_lens'])
        avg_ep_rews = np.mean([np.sum(ep_rews) for ep_rews in self.logger['batch_rews']])
        avg_actor_loss = np.mean([losses for losses in self.logger['actor_losses']])
        avg_critic_loss = np.mean([loss for loss in self.logger['critic_loss']])
        avg_approx_kl = np.mean([approx_kls for approx_kls in self.logger['avg_approx_kl']])
        avg_clipfracs = np.mean([clipfrac for clipfrac in self.logger['clipfracs']])
        explained_var = self.logger['explained_var']

        #Writing metrics in file
        self.csv_writer.writerow([
            self.logger['epoch'],
            round(time.time() - self.logger['walltime_start'], 2),
            self.logger['global_step'],
            avg_ep_lens,
            avg_ep_rews,
            avg_actor_loss,
            avg_approx_kl,
            avg_critic_loss,
            avg_clipfracs,
            explained_var,
            global_step / int(time.time() - self.logger['walltime_start'])
        ])
        self.log_file.flush()
        # Print logging statements
        print(flush=True)
        print(f"-------------------- Iteration #{epoch} --------------------", flush=True)
        print(f"Average Episodic Length: {avg_ep_lens}", flush=True)
        print(f"Average Episodic Return: {avg_ep_rews}", flush=True)
        print(f"Average Actor Loss: {avg_actor_loss}", flush=True)
        print(f"Approx_kl: {avg_approx_kl}", flush=True)
        print(f"Timesteps So Far: {global_step}", flush=True)
        print(f"Iteration took: {delta_t} secs", flush=True)
        print(f"------------------------------------------------------", flush=True)
        print(flush=True)

        # Reset batch-specific logging data
        self.logger['batch_lens'] = []
        self.logger['batch_rews'] = []
        self.logger['actor_losses'] = []
        self.logger['avg_approx_kl'] = []

def train(env, args, actor_path=None, critic_path=None):
    """
    Trains the PPO model.

    Parameters:
        env        - the Gym environment
        args       - argparse.Namespace from parse_args()
        actor_path - optional path to pre-trained actor .onnx
        critic_path- optional path to pre-trained critic .onnx
    """
    print(f"Training", flush=True)

    num_inputs  = env.observation_space.shape[0]
    num_outputs = env.action_space.shape[0]

    if actor_path is not None and critic_path is not None:
        print(f"Training from loaded models.", flush=True)
    else:
        print(f"Training from scratch.", flush=True)

    model = PPO(
        actor_path=actor_path,
        critic_path=critic_path,
        num_inputs=num_inputs,
        num_outputs=num_outputs,
        env=env,
        args=args,
    )
    model.update_agent(total_timesteps=args.total_timesteps)
    model.log_file.close()
    print("---------Saving LAST models as onnx----------")
    aidge_onnx.export_onnx(model.actor, path_to_save=f"./models/ppo/Actor_{model.exp_name}.onxx")
    aidge_onnx.export_onnx(model.critic, path_to_save=f"./models/ppo/Critic_{model.exp_name}.onnx")


def main():
    args = parse_args()

    # Seeding
    random.seed(args.seed)
    np.random.seed(args.seed)

    env = gym.make(args.gym_id, render_mode="rgb_array", max_episode_steps=500)
    timestamp = time.time()
    date = datetime.fromtimestamp(timestamp).strftime("%d-%m-%Y_%Hh%M")
    if args.capture_video:
        env = gym.wrappers.RecordVideo(env, f"./results/videos/{args.exp_name}__{args.gym_id}__seed{args.seed}__{date}")
    
    train(env=env, args=args)
    
    env.close()


if __name__ == '__main__':
    main()
