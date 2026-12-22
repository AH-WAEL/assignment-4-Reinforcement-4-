# CMPS458 Assignment 4: Policy Gradient (A2C, PPO, SAC)

Simple PyTorch implementations of **A2C** (bonus), **PPO** and **SAC** trained on three Gymnasium
classical environments (**CartPole-v1, Acrobot-v1, MountainCar-v0**), with a discount factor x learning
rate hyperparameter sweep, 100 test episodes per environment, recorded videos and Weights & Biases logging.

The full write-up with answers to the questions is in **[REPORT.md](REPORT.md)** (also `REPORT.pdf`).

## Files

| File | What it is |
|---|---|
| `agents.py` | A2C, PPO, SAC (discrete-action version) and the DDQN baseline from Assignment 3 |
| `run.py` | Gymnasium run script: hyperparameter sweep, best-model selection, 100 tests, RecordVideo, W&B |
| `plots.py` | Makes the charts in `charts/` from `results/` |
| `results/` | `sweep.json` (all 81 runs), `best.json` (best runs + test stats), per-episode CSVs |
| `charts/` | Tuning heatmaps, learning curves, test duration plots, training time |
| `videos/` | One recorded episode of each best agent |
| `models/` | Saved policy networks (`*_best.pt` = the tested ones, `all/` = every run) |

## How to run

```bash
pip install -r requirements.txt
wandb login                          # once
python run.py --workers 2            # sweep: 3 envs x 3 models x 9 (gamma, lr) pairs, then tests + videos
python run.py --ddqn --workers 2     # DDQN baseline (Assignment 3 settings) for Question 2
python run.py --extra --gammas 0.99 --lrs 1e-3     # extra check outside the grid (gamma 0.99)
python run.py --extra --envs Acrobot-v1 --algos SAC --gammas 0.9 0.99 --lrs 1e-3 --entropy-ratio 0.98   # SAC diagnostic
python plots.py                      # charts
```

All runs are in the W&B project: https://forge.coreweave.com/wandb/mohamed-awad05-cairo-university/CMPS458-Assignment4

(They were logged with `WANDB_MODE=offline` and uploaded with `wandb sync wandb/offline-run-*`.)

## Hyperparameter grid (from the assignment)

- Discount factor γ: 0.5, 0.7, 0.9
- Learning rate: 1e-3, 1e-4, 1e-5

The best pair is the one with the highest mean return over the last 20 training episodes. Each best agent
is tested for 100 episodes twice: sampling actions from π (main result) and greedily (argmax).

Everything else is fixed (2 hidden layers of 128, Adam, entropy coefficient 0.01 for A2C/PPO,
PPO clip 0.2 with 1024-step rollouts and 10 epochs, SAC batch 64 with a 50k replay memory and
learned entropy temperature α).
