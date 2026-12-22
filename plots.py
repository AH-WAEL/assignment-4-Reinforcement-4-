"""
Makes the report charts from the files run.py writes in results/.
(The same numbers are also in Weights & Biases; these PNGs are for the report.)
Usage: python plots.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ENVS = ["CartPole-v1", "Acrobot-v1", "MountainCar-v0"]
ALGOS = ["A2C", "PPO", "SAC"]
COLORS = {"A2C": "#257de0", "PPO": "#f47230", "SAC": "#00b894", "DDQN": "#b07d00"}
GAMMAS, LRS = [0.5, 0.7, 0.9], [1e-3, 1e-4, 1e-5]
GOAL = {"CartPole-v1": "longer is better (max 500)",
        "Acrobot-v1": "shorter is better (500 = failed)",
        "MountainCar-v0": "shorter is better (200 = failed)"}

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
                     "axes.edgecolor": "#999999", "axes.titleweight": "bold", "axes.axisbelow": True})
os.makedirs("charts", exist_ok=True)
sweep = pd.DataFrame(json.load(open("results/sweep.json")))
best = pd.DataFrame(json.load(open("results/best.json")))


def smooth(y, k=20):
    return pd.Series(y).rolling(k, min_periods=1).mean().values


for env in ENVS:
    # 1) tuning heatmaps: eval return for every (gamma, lr) pair
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    s = sweep[sweep.env == env]
    vmin, vmax = s.last20_mean_return.min(), s.last20_mean_return.max()
    for ax, algo in zip(axes, ALGOS):
        grid = np.array([[s[(s.algo == algo) & (s.gamma == g) & (np.isclose(s.lr, lr))]
                          .last20_mean_return.values[0] for lr in LRS] for g in GAMMAS])
        ax.imshow(grid, cmap="Blues", vmin=vmin, vmax=vmax + 1e-9, aspect="auto")
        for i in range(3):
            for j in range(3):
                frac = (grid[i, j] - vmin) / (vmax - vmin + 1e-9)
                ax.text(j, i, f"{grid[i, j]:.0f}", ha="center", va="center",
                        color="white" if frac > 0.55 else "#191919", fontsize=11)
        bi, bj = np.unravel_index(grid.argmax(), grid.shape)
        ax.add_patch(plt.Rectangle((bj - 0.5, bi - 0.5), 1, 1, fill=False, ec="#191919", lw=2))
        ax.set_xticks(range(3), [f"{lr:g}" for lr in LRS]); ax.set_yticks(range(3), GAMMAS)
        ax.set_xlabel("learning rate"); ax.set_ylabel("discount factor γ"); ax.grid(False)
        ax.set_title(algo)
    fig.suptitle(f"{env}: mean return of the last 20 training episodes per (γ, lr)  [box = best]")
    fig.tight_layout(); fig.savefig(f"charts/{env}_tuning_heatmap.png", dpi=130); plt.close(fig)

    # 2) learning curves of the best run of each model (+ DDQN baseline)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for algo in ALGOS + ["DDQN"]:
        row = best[(best.env == env) & (best.algo == algo)]
        if row.empty:
            continue
        row = row.iloc[0]
        df = pd.read_csv(f"results/train/{row['name']}.csv")
        ax.plot(df.step, smooth(df.ret), color=COLORS[algo], lw=2,
                label=f"{algo} (γ={row.gamma}, lr={row.lr:g})")
    ax.set_xlabel("environment steps"); ax.set_ylabel("episode return (moving avg of 20)")
    ax.set_title(f"{env}: training curves of the best configuration")
    ax.legend(frameon=True, framealpha=0.9, edgecolor="none", loc="best"); fig.tight_layout()
    fig.savefig(f"charts/{env}_learning_curves.png", dpi=130); plt.close(fig)

    # 3) 100 test episode durations (stability), one panel per model, same y-axis
    models = [a for a in ALGOS + ["DDQN"] if os.path.exists(f"results/test/{env}_{a}.csv")]
    fig, axes = plt.subplots(1, len(models), figsize=(3.2 * len(models), 3.4), sharey=True)
    for ax, algo in zip(np.atleast_1d(axes), models):
        df = pd.read_csv(f"results/test/{env}_{algo}.csv")
        if algo == "DDQN":       # DDQN is tested greedily (epsilon = 0) only
            ax.plot(df.episode, df.duration, "o", ms=4, color=COLORS[algo], label="greedy")
            ax.set_title(f"{algo}\ngreedy {df.duration.mean():.0f} ± {df.duration.std():.0f}", fontsize=9)
        else:
            ax.plot(df.episode, df.duration_greedy, "o", ms=5, mfc="none", color="#8c8c8c", label="greedy")
            ax.plot(df.episode, df.duration, "o", ms=4, color=COLORS[algo], label="sampled from π")
            ax.set_title(f"{algo}\nsampled {df.duration.mean():.0f} ± {df.duration.std():.0f}"
                         f" | greedy {df.duration_greedy.mean():.0f} ± {df.duration_greedy.std():.0f}",
                         fontsize=9)
        ax.legend(frameon=False, fontsize=8, loc="best")
        ax.set_xlabel("test episode")
    np.atleast_1d(axes)[0].set_ylabel("episode duration (steps)")
    fig.suptitle(f"{env}: 100 test episodes, {GOAL[env]}")
    fig.tight_layout(); fig.savefig(f"charts/{env}_test_durations.png", dpi=130); plt.close(fig)

# 4) training time of the best run, per environment
fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
for ax, env in zip(axes, ENVS):
    rows = best[best.env == env].set_index("algo")
    models = [a for a in ALGOS + ["DDQN"] if a in rows.index]
    t = [rows.loc[a, "train_time_sec"] for a in models]
    bars = ax.bar(models, t, color=[COLORS[a] for a in models], width=0.6)
    for b, a in zip(bars, models):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(),
                f"{b.get_height():.0f}s\n{rows.loc[a, 'steps'] // 1000}k steps",
                ha="center", va="bottom", fontsize=8)
    ax.set_title(env); ax.set_ylabel("training time (s)"); ax.grid(axis="x", visible=False)
    ax.set_ylim(0, max(t) * 1.3)
fig.suptitle("Wall-clock training time of the best run (1 CPU core each)")
fig.tight_layout(); fig.savefig("charts/training_time.png", dpi=130); plt.close(fig)
# 5) extra check outside the grid: gamma 0.99 vs gamma 0.9 (both lr 1e-3)
if os.path.exists("results/extra.json"):
    extra = pd.DataFrame(json.load(open("results/extra.json")))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, env in zip(axes, ENVS):
        x = np.arange(len(ALGOS))
        g09 = [sweep[(sweep.env == env) & (sweep.algo == a) & (sweep.gamma == 0.9) & np.isclose(sweep.lr, 1e-3)]
               .last20_mean_return.values[0] for a in ALGOS]
        g099 = [extra[(extra.env == env) & (extra.algo == a)].last20_mean_return.values[0] for a in ALGOS]
        b1 = ax.bar(x - 0.2, g09, 0.38, color="#9cc3ef", label="γ = 0.9 (best grid value)")
        b2 = ax.bar(x + 0.2, g099, 0.38, color="#257de0", label="γ = 0.99 (extra)")
        for b in list(b1) + list(b2):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{b.get_height():.0f}",
                    ha="center", va="bottom" if b.get_height() >= 0 else "top", fontsize=8)
        ax.set_xticks(x, ALGOS); ax.set_title(env); ax.axhline(0, color="#999999", lw=0.8)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("mean return, last 20 training episodes")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 0.93))
    fig.suptitle("Extra check (outside the assignment grid): does a larger discount factor help? lr = 1e-3")
    fig.tight_layout(rect=(0, 0, 1, 0.88)); fig.savefig("charts/extra_gamma_0.99.png", dpi=130); plt.close(fig)
print("charts written to charts/")
