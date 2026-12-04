

import subprocess
import argparse

def parse_args():
    parser =  argparse.ArgumentParser()
    parser.add_argument("--model",           type=str, default="ppo")
    parser.add_argument("--mode",            type=str, default="aidge")
    parser.add_argument("--gym-id",          type=str, default="LunarLanderContinuous-v3")
    parser.add_argument("--total-timesteps", type=int, default=1_000_000)
    parser.add_argument("--num-seeds",       type=int, default=10)
    parser.add_argument("--workers",         type=int, default=1,
                        help="max parallel runs (tune to your CPU core count)")
    
    return parser.parse_args()

def main():
    args = parse_args()
    seeds = range(args.num_seeds)
    procs = []
    max_jobs = args.workers

    print(f"====== Lauching {args.mode} implementation ======")

    for seed in seeds:


        if args.model=="ppo":
            if args.mode=="aidge":
                if seed==0:
                    print("we be capturing vids")
                    cmd = [
                    "/d/hramilis/.conda/envs/ppo_stable/bin/python", "/d/hramilis/Documents/SFE/clean_aidgerl/ppo_aidge.py",
                    "--gym-id", args.gym_id,
                    "--seed", str(seed),
                    "--total-timesteps", str(args.total_timesteps),
                    "--capture-video"
                ]
                else:
                    cmd = [
                        "/d/hramilis/.conda/envs/ppo_stable/bin/python", "/d/hramilis/Documents/SFE/clean_aidgerl/src/algorithms/ppo/ppo_continuous_cleanrl.py",
                        "--gym-id", args.gym_id,
                        "--seed", str(seed),
                        "--total-timesteps", str(args.total_timesteps),
                    ]
                
            if args.mode=="cleanrl":
                if seed==0:
                    print("we be capturing vids")
                    cmd = [
                    "/d/hramilis/.conda/envs/ppo_stable/bin/python", "/d/hramilis/Documents/SFE/clean_aidgerl/src/algorithms/ppo/ppo_continuous_cleanrl.py",
                    "--gym-id", args.gym_id,
                    "--seed", str(seed),
                    "--total-timesteps", str(args.total_timesteps),
                    "--capture-video"
                ]
                else:
                    cmd = [
                        "/d/hramilis/.conda/envs/ppo_stable/bin/python", "/d/hramilis/Documents/SFE/clean_aidgerl/src/algorithms/ppo/ppo_continuous_cleanrl.py",
                        "--gym-id", args.gym_id,
                        "--seed", str(seed),
                        "--total-timesteps", str(args.total_timesteps),
                    ]
        elif args.model=="sac":
            if args.mode=="aidge":
                if seed==0:
                    print("we be capturing vids")
                    cmd = [
                    "/d/hramilis/.conda/envs/ppo_stable/bin/python", "/d/hramilis/Documents/SFE/clean_aidgerl/src/algorithms/sac/sac_aidge.py",
                    "--gym-id", args.gym_id,
                    "--seed", str(seed),
                    "--total-timesteps", str(args.total_timesteps),
                    "--capture-video"
                ]
                else:
                    cmd = [
                        "/d/hramilis/.conda/envs/ppo_stable/bin/python", "/d/hramilis/Documents/SFE/clean_aidgerl/src/algorithms/sac/sac_aidge.py",
                        "--gym-id", args.gym_id,
                        "--seed", str(seed),
                        "--total-timesteps", str(args.total_timesteps),
                    ]
                
            if args.mode=="cleanrl":
                cmd = [
                    "/d/hramilis/.conda/envs/ppo_stable/bin/python", "/d/hramilis/Documents/SFE/clean_aidgerl/src/algorithms/sac/sac_continuous_cleanrl.py",
                    "--gym-id", args.gym_id,
                    "--seed", str(seed),
                    "--total-timesteps", str(args.total_timesteps),
                ]

        print(f"Lauching seed {seed}: {' '.join(cmd)}")
        procs.append(subprocess.Popen(cmd))

        if len(procs) >= max_jobs:
            procs.pop(0).wait()

    for p in procs:
        p.wait()

    print("All seeds done.")

if __name__ == "__main__":
    main()
