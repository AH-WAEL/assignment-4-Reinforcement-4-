
import argparse
import csv
import json
import os
import shutil
import time
from multiprocessing import Pool

import gymnasium as gym
import numpy as np
import torch
import wandb

from agents import A2C, DDQN, PPO, SAC, mlp

PROJECT = "CMPS458-Assignment4"
ENVS = ["CartPole-v1", "Acrobot-v1", "MountainCar-v0"]
ALGOS = {"A2C": A2C, "PPO": PPO, "SAC": SAC, "DDQN": DDQN}

# Hyperparameter grid from the assignment
GAMMAS = [0.5, 0.7, 0.9]
LRS = [1e-3, 1e-4, 1e-5]

# Training budget in environment steps. A2C/PPO are cheap per step but need more steps
# (on-policy); SAC/DDQN do a gradient update every step, so they get fewer steps.
STEPS = {
    "CartPole-v1":    {"A2C": 100_000, "PPO": 100_000, "SAC": 30_000, "DDQN": 30_000},
    "Acrobot-v1":     {"A2C": 100_000, "PPO": 100_000, "SAC": 30_000, "DDQN": 30_000},
    "MountainCar-v0": {"A2C": 150_000, "PPO": 150_000, "SAC": 50_000, "DDQN": 50_000},
}

DDQN_RUNS = {
    "CartPole-v1":    [dict(gamma=0.99, lr=3e-4, eps_decay=2_500), dict(gamma=0.9, lr=1e-3, eps_decay=2_500)],
    "Acrobot-v1":     [dict(gamma=0.99, lr=1e-3, eps_decay=5_000), dict(gamma=0.9, lr=1e-3, eps_decay=5_000)],
    "MountainCar-v0": [dict(gamma=0.99, lr=1e-3, eps_decay=20_000), dict(gamma=0.9, lr=1e-3, eps_decay=20_000)],
}

os.makedirs("results/train", exist_ok=True)
os.makedirs("results/test", exist_ok=True)
os.makedirs("models/all", exist_ok=True)
os.makedirs("videos", exist_ok=True)


def run_name(env_name, algo, gamma, lr):
    return f"{env_name}_{algo}_g{gamma}_lr{lr:g}"


def make_agent(algo, env, gamma, lr, **kwargs):
    n_obs = env.observation_space.shape[0]
    n_act = env.action_space.n
    return ALGOS[algo](n_obs, n_act, gamma, lr, **kwargs)


def choose(policy, s, greedy):
    with torch.no_grad():
        out = policy(torch.as_tensor(s, dtype=torch.float32))
    return int(out.argmax()) if greedy else int(torch.distributions.Categorical(logits=out).sample())


def evaluate(policy, env_name, episodes, seed=1000, greedy=True):
    """Runs the trained policy. Returns lists of returns and durations."""
    env = gym.make(env_name)
    returns, durations = [], []
    for ep in range(episodes):
        s, _ = env.reset(seed=seed + ep)
        done, total, steps = False, 0.0, 0
        while not done:
            a = choose(policy, s, greedy)
            s, r, terminated, truncated, _ = env.step(a)
            total, steps, done = total + r, steps + 1, terminated or truncated
        returns.append(total)
        durations.append(steps)
    env.close()
    return returns, durations


def train_one(job):
    """Train one agent with one (gamma, lr) pair. Logs every episode to W&B and to a CSV."""
    env_name, algo, gamma, lr, extra = job["env"], job["algo"], job["gamma"], job["lr"], job.get("extra", {})
    torch.set_num_threads(1)
    torch.manual_seed(0); np.random.seed(0)
    name = run_name(env_name, algo, gamma, lr) + job.get("tag", "")
    total_steps = STEPS[env_name][algo]

    env = gym.make(env_name)
    agent = make_agent(algo, env, gamma, lr, **extra)
    run = wandb.init(project=PROJECT, group=f"{env_name}-{algo}", job_type="tuning", name=name,
                     config=dict(env=env_name, algo=algo, gamma=gamma, lr=lr, steps=total_steps, **extra))

    rows, start = [], time.time()
    s, _ = env.reset(seed=0)
    ep_return, ep_len, episode = 0.0, 0, 0
    for t in range(1, total_steps + 1):
        a = agent.act(s)
        s2, r, terminated, truncated, _ = env.step(a)
        agent.step(s, a, r, s2, terminated, truncated)
        s, ep_return, ep_len = s2, ep_return + r, ep_len + 1
        if terminated or truncated:
            episode += 1
            row = dict(step=t, episode=episode, ret=ep_return, length=ep_len, time=time.time() - start)
            rows.append(row)
            run.log({"train/episode_return": ep_return, "train/episode_length": ep_len,
                     "train/episode": episode, "train/wall_time": row["time"]}, step=t)
            s, _ = env.reset()
            ep_return, ep_len = 0.0, 0
    train_time = time.time() - start
    env.close()

    eval_returns, _ = evaluate(agent.policy, env_name, episodes=10)
    score = float(np.mean(eval_returns))
    last = [r["ret"] for r in rows[-20:]] or [0.0]
    run.summary.update({"eval/mean_return": score, "train/time_sec": train_time,
                        "train/last20_mean_return": float(np.mean(last))})
    run.finish()

    with open(f"results/train/{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["step", "episode", "ret", "length", "time"])
        w.writeheader(); w.writerows(rows)
    torch.save(agent.policy.state_dict(), f"models/all/{name}.pt")
    print(f"{name:45s} eval={score:8.1f} last20={np.mean(last):8.1f} time={train_time:6.0f}s", flush=True)
    return dict(name=name, env=env_name, algo=algo, gamma=gamma, lr=lr, eval_mean_return=score,
                last20_mean_return=float(np.mean(last)), train_time_sec=train_time,
                episodes=episode, steps=total_steps)


def test_and_record(best):

    env_name, algo = best["env"], best["algo"]
    env = gym.make(env_name)
    policy = mlp(env.observation_space.shape[0], env.action_space.n)
    env.close()
    policy.load_state_dict(torch.load(f"models/all/{best['name']}.pt"))
    shutil.copy(f"models/all/{best['name']}.pt", f"models/{env_name}_{algo}_best.pt")
    main_greedy = algo == "DDQN"

    run = wandb.init(project=PROJECT, group=f"{env_name}-{algo}", job_type="test",
                     name=f"TEST_{env_name}_{algo}", config=best)
    returns, durations = evaluate(policy, env_name, episodes=100, seed=5000, greedy=main_greedy)
    g_returns, g_durations = evaluate(policy, env_name, episodes=100, seed=5000, greedy=True)
    for i in range(100):
        run.log({"test/episode": i, "test/duration": durations[i], "test/return": returns[i],
                 "test/duration_greedy": g_durations[i]})
    with open(f"results/test/{env_name}_{algo}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["episode", "duration", "return", "duration_greedy", "return_greedy"])
        w.writerows([[i, durations[i], returns[i], g_durations[i], g_returns[i]] for i in range(100)])

    # RecordVideo wrapper: record one episode of the trained agent (same action mode as the test)
    video_env = gym.wrappers.RecordVideo(gym.make(env_name, render_mode="rgb_array"),
                                         video_folder="videos", name_prefix=f"{env_name}_{algo}",
                                         episode_trigger=lambda ep: True, disable_logger=True)
    torch.manual_seed(42)
    s, _ = video_env.reset(seed=42)
    done = False
    while not done:
        s, _, terminated, truncated, _ = video_env.step(choose(policy, s, main_greedy))
        done = terminated or truncated
    video_env.close()
    video = f"videos/{env_name}_{algo}-episode-0.mp4"
    if os.path.exists(video):
        run.log({"video": wandb.Video(video, format="mp4")})

    summary = dict(mean_duration=float(np.mean(durations)), std_duration=float(np.std(durations)),
                   min_duration=int(np.min(durations)), max_duration=int(np.max(durations)),
                   mean_return=float(np.mean(returns)), std_return=float(np.std(returns)),
                   greedy_mean_duration=float(np.mean(g_durations)),
                   greedy_std_duration=float(np.std(g_durations)),
                   greedy_mean_return=float(np.mean(g_returns)),
                   mode="greedy" if main_greedy else "sampled")
    run.summary.update({f"test/{k}": v for k, v in summary.items()})
    run.finish()
    print(f"TEST {env_name} {algo}: {summary}", flush=True)
    return {**best, **{f"test_{k}": v for k, v in summary.items()}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--envs", nargs="+", default=ENVS)
    p.add_argument("--algos", nargs="+", default=["A2C", "PPO", "SAC"])
    p.add_argument("--ddqn", action="store_true", help="run the DDQN baseline instead of the sweep")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--retest", action="store_true", help="skip training; re-select best runs and test")
    p.add_argument("--gammas", nargs="+", type=float, default=GAMMAS)
    p.add_argument("--lrs", nargs="+", type=float, default=LRS)
    p.add_argument("--entropy-ratio", type=float, default=None,
                   help="SAC only: target entropy = ratio * log(n_actions) (default 0.5)")
    p.add_argument("--extra", action="store_true",
                   help="extra runs outside the assignment grid: saved to results/extra.json, not tested")
    args = p.parse_args()

    if args.retest:
        results = json.load(open("results/ddqn.json" if args.ddqn else "results/sweep.json"))
        results = [r for r in results if r["env"] in args.envs]
    elif args.ddqn:
        jobs = [dict(env=e, algo="DDQN", gamma=c["gamma"], lr=c["lr"], extra={"eps_decay": c["eps_decay"]})
                for e in args.envs for c in DDQN_RUNS[e]]
    else:
        jobs = [dict(env=e, algo=a, gamma=g, lr=lr)
                for e in args.envs for a in args.algos for g in args.gammas for lr in args.lrs]
        if args.entropy_ratio is not None:
            for j in jobs:
                j["extra"], j["tag"] = {"entropy_ratio": args.entropy_ratio}, f"_ent{args.entropy_ratio}"

    if not args.retest:
        with Pool(args.workers) as pool:
            results = pool.map(train_one, jobs, chunksize=1)
        tag = "ddqn" if args.ddqn else ("extra" if args.extra else "sweep")
        old = json.load(open(f"results/{tag}.json")) if os.path.exists(f"results/{tag}.json") else []
        keep = [r for r in old if r["name"] not in {x["name"] for x in results}]
        json.dump(keep + results, open(f"results/{tag}.json", "w"), indent=2)

    if args.extra:
        return
    # best (gamma, lr) per environment and model -> 100 tests + video
    tested = []
    for env_name in args.envs:
        for algo in (["DDQN"] if args.ddqn else args.algos):
            runs = [r for r in results if r["env"] == env_name and r["algo"] == algo]
            if args.ddqn:
                runs = [r for r in runs if r["gamma"] == 0.99]       # Assignment 3 settings
            # best = highest average return over the last 20 training episodes
            best = max(runs, key=lambda r: (r["last20_mean_return"], r["eval_mean_return"]))
            tested.append(test_and_record(best))
    old = json.load(open("results/best.json")) if os.path.exists("results/best.json") else []
    keep = [r for r in old if (r["env"], r["algo"]) not in {(x["env"], x["algo"]) for x in tested}]
    json.dump(keep + tested, open("results/best.json", "w"), indent=2)


if __name__ == "__main__":
    main()
