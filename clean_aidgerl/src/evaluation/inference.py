import gymnasium as gym
import numpy as np
import random
import os
import aidge_core
import aidge_onnx
import tyro
import seaborn as sns
import matplotlib.pyplot as plt
from torch.utils.tensorboard import SummaryWriter
import pandas as pd
from tqdm import tqdm
  
import time
from dataclasses import dataclass
from datetime import datetime
from src.algorithms.ppo.ppo_aidge import PPO, PPOArgs
from src.algorithms.sac.sac_aidge import SAC, SACArgs

@dataclass
class TestArgs:
    """Test training configuration"""
    # Experiment
    exp_name: str = os.path.splitext(os.path.basename(__file__))[0]
    """name of the experiment"""
    gym_id: str = "LunarLanderContinuous-v3"
    """Gym environment id"""
    algo: str = None
    """Algo to use"""
    seed: int = 1
    """random seed"""
    number_of_episodes: int = 100
    """total number of training timesteps"""
    capture_video: bool = False
    """record video to videos/ folder"""
    logcsv: bool = True
    """write CSV logs"""


def set_seed(seed):
    """Set seeds for all random number generators"""
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)


if __name__ == "__main__":
    args, _ = tyro.cli(TestArgs, return_unknown_args=True)

    log_dir = f"test_runs/{args.algo}_{args.gym_id}_{args.seed}"
    writer = SummaryWriter(log_dir=log_dir)
    sns.set_theme(style="whitegrid", palette="muted")
    eval_records = []

    global_step = getattr(args, "global_step", 0)

    ep_returns   = []
    ep_lengths   = []
    ep_successes = []
    terminations = 0
    truncations  = 0

    set_seed(args.seed)
    env = gym.make("LunarLanderContinuous-v3", render_mode="rgb_array", max_episode_steps=500)
    env = gym.wrappers.RecordEpisodeStatistics(env)

    date = time.time()
    if args.capture_video:
        env = gym.wrappers.RecordVideo(env, video_folder=f"videos/test/{date}")
    
    ppo_args, _ =tyro.cli(PPOArgs, return_unknown_args=True)
    sac_args, _ = tyro.cli(SACArgs, return_unknown_args=True)
    dead = False
    
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    act_scale = (env.action_space.high - env.action_space.low) / 2.0
    act_biais = (env.action_space.high + env.action_space.low) / 2.0
    
    ppo = PPO(
        actor_path="/d/hramilis/Documents/SFE/clean_aidgerl/models/ppo/Actor_ppo.onnx",
        critic_path=None,
        num_inputs=obs_dim,
        num_outputs=act_dim,
        env=env,
        args=ppo_args
    )

    sac = SAC(
        actor_path="/d/hramilis/Documents/SFE/clean_aidgerl/models/sac/Actor_sac.onnx",
        critic_path=None,
        obs_dim=obs_dim,
        act_dim=act_dim,
        env=env,
        args=sac_args
    )
    
    for num_ep in tqdm(range(args.number_of_episodes)):
        obs, _ = env.reset(seed=args.seed + num_ep) 
        dead = False
        ep_reward = 0.0
        ep_len = 0

        while not dead:

            if args.algo == "ppo":
                action, _ = ppo.get_action(obs)
            elif args.algo == "sac":
                action, _, _, _ = sac.get_action(obs, act_scale=act_scale, act_bias=act_biais)
            elif args.algo == None:
                action = env.action_space.sample()

            next_obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            ep_len += 1
            
            dead = terminated or truncated
            obs = next_obs

            ep_returns.append(ep_reward)
            ep_lengths.append(ep_len)
            
            if terminated:
                terminations += 1
            if truncated:
                truncations += 1
            if "is_success" in info:
                ep_successes.append(info["is_success"])

        eval_records.append({
        "episode": num_ep + 1,
        "return": ep_reward,
        "length": ep_len,
        "outcome": "Terminated" if terminated else "Truncated",
        "algo": args.algo.upper() if args.algo else "Random"
    })
    env.close()
    # 1. Convert records to a pandas DataFrame
    df = pd.DataFrame(eval_records)

    # 2. Create Seaborn Visualizations
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Plot A: Return distribution with Kernel Density Estimate (KDE)
    sns.histplot(
        data=df,
        x="return",
        hue="outcome",
        kde=True,
        ax=axes[0],
        palette={"Terminated": "#e74c3c", "Truncated": "#3498db"}
    )
    axes[0].set_title(f"Return Distribution ({args.algo.upper() if args.algo else 'Random'})", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Episode Return")
    axes[0].set_ylabel("Count")

    # Plot B: Episode Return vs. Episode Length
    sns.scatterplot(
        data=df,
        x="length",
        y="return",
        hue="outcome",
        style="outcome",
        s=100,
        ax=axes[1],
        palette={"Terminated": "#e74c3c", "Truncated": "#3498db"}
    )
    axes[1].set_title("Return vs. Episode Length", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Episode Length (Steps)")
    axes[1].set_ylabel("Episode Return")

    plt.tight_layout()

    # 3. Option A: Save plot locally
    timestamp = time.time()
    date = datetime.fromtimestamp(timestamp).strftime("%d-%m-%Y_%Hh%M")
    plt.savefig(f"./results/plots/testing/eval_{args.algo}_summary.png", dpi=300)

    writer.add_scalar("eval/mean_return", np.mean(ep_returns), global_step)
    writer.add_scalar("eval/std_return", np.std(ep_returns), global_step)
    writer.add_scalar("eval/min_return", np.min(ep_returns), global_step)
    writer.add_scalar("eval/max_return", np.max(ep_returns), global_step)
    writer.add_scalar("eval/mean_ep_length", np.mean(ep_lengths), global_step)
    writer.add_scalar("eval/termination_rate", terminations / args.number_of_episodes, global_step)
    writer.add_scalar("eval/truncation_rate", truncations / args.number_of_episodes, global_step)

    if ep_successes:
        writer.add_scalar("eval/success_rate", np.mean(ep_successes), global_step)

    writer.add_histogram("eval/returns_distribution", np.array(ep_returns), global_step)

    writer.flush()
    writer.close()