
import copy
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


def mlp(n_in, n_out, hidden=128):
    return nn.Sequential(
        nn.Linear(n_in, hidden), nn.ReLU(),
        nn.Linear(hidden, hidden), nn.ReLU(),
        nn.Linear(hidden, n_out),
    )


def to_tensor(x):
    return torch.as_tensor(np.array(x), dtype=torch.float32)


class BaseAgent:
    def act(self, state, greedy=False):
        with torch.no_grad():
            out = self.policy(to_tensor(state))
        if greedy:                                   # test time: best action
            return int(out.argmax())
        return int(Categorical(logits=out).sample())  # training: sample from pi(a|s)


class A2C(BaseAgent):
    def __init__(self, n_obs, n_act, gamma, lr, n_steps=16, ent_coef=0.01):
        self.actor = mlp(n_obs, n_act)      # outputs logits of pi(a|s)
        self.critic = mlp(n_obs, 1)         # outputs V(s)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.gamma, self.n_steps, self.ent_coef = gamma, n_steps, ent_coef
        self.policy = self.actor
        self.rollout = []

    def step(self, s, a, r, s2, terminated, truncated):
        if truncated and not terminated:     # time limit hit: the episode did not really end,
            with torch.no_grad():            # so add the value of the next state (bootstrapping)
                r += self.gamma * self.critic(to_tensor(s2)).item()
        self.rollout.append((s, a, r, s2, terminated or truncated))
        if len(self.rollout) == self.n_steps or terminated or truncated:
            self.learn()
            self.rollout = []

    def learn(self):
        s, a, r, s2, done = zip(*self.rollout)
        s, a = to_tensor(s), torch.tensor(a)

        # n-step return: R = r + gamma * R_next, starting from V(last next state)
        with torch.no_grad():
            R = 0.0 if done[-1] else self.critic(to_tensor(s2[-1])).item()
        returns = []
        for reward in reversed(r):
            R = reward + self.gamma * R
            returns.insert(0, R)
        returns = torch.tensor(returns, dtype=torch.float32)

        values = self.critic(s).squeeze(1)              # V(s)
        advantage = returns - values                    # A(s,a) = Q(s,a) - V(s)

        dist = Categorical(logits=self.actor(s))
        actor_loss = -(dist.log_prob(a) * advantage.detach()).mean() \
                     - self.ent_coef * dist.entropy().mean()
        critic_loss = 0.5 * advantage.pow(2).mean()

        self.actor_opt.zero_grad(); actor_loss.backward(); self.actor_opt.step()
        self.critic_opt.zero_grad(); critic_loss.backward(); self.critic_opt.step()

class PPO(BaseAgent):
    def __init__(self, n_obs, n_act, gamma, lr, rollout_len=1024, epochs=10,
                 batch_size=64, clip=0.2, ent_coef=0.01):
        self.actor = mlp(n_obs, n_act)
        self.critic = mlp(n_obs, 1)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.gamma, self.rollout_len, self.epochs = gamma, rollout_len, epochs
        self.batch_size, self.clip, self.ent_coef = batch_size, clip, ent_coef
        self.policy = self.actor
        self.rollout = []

    def step(self, s, a, r, s2, terminated, truncated):
        if truncated and not terminated:
            with torch.no_grad():
                r += self.gamma * self.critic(to_tensor(s2)).item()
        self.rollout.append((s, a, r, s2, terminated or truncated))
        if len(self.rollout) == self.rollout_len:
            self.learn()
            self.rollout = []

    def learn(self):
        s, a, r, s2, done = zip(*self.rollout)
        s, a = to_tensor(s), torch.tensor(a)

        # discounted returns inside the rollout (reset to 0 when an episode ends)
        with torch.no_grad():
            R = 0.0 if done[-1] else self.critic(to_tensor(s2[-1])).item()
        returns = []
        for reward, d in zip(reversed(r), reversed(done)):
            R = reward + self.gamma * R * (1 - d)
            returns.insert(0, R)
        returns = torch.tensor(returns, dtype=torch.float32)

        with torch.no_grad():
            old_log_prob = Categorical(logits=self.actor(s)).log_prob(a)   # pi_old(a|s)
            advantage = returns - self.critic(s).squeeze(1)
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)

        for _ in range(self.epochs):                        # reuse the same batch several times
            for idx in torch.randperm(len(s)).split(self.batch_size):
                dist = Categorical(logits=self.actor(s[idx]))
                ratio = torch.exp(dist.log_prob(a[idx]) - old_log_prob[idx])   # pi_new / pi_old
                clipped = torch.clamp(ratio, 1 - self.clip, 1 + self.clip)
                actor_loss = -torch.min(ratio * advantage[idx], clipped * advantage[idx]).mean() \
                             - self.ent_coef * dist.entropy().mean()
                critic_loss = (self.critic(s[idx]).squeeze(1) - returns[idx]).pow(2).mean()

                self.actor_opt.zero_grad(); actor_loss.backward(); self.actor_opt.step()
                self.critic_opt.zero_grad(); critic_loss.backward(); self.critic_opt.step()



class ReplayMemory:
    def __init__(self, size):
        self.memory = deque(maxlen=size)

    def push(self, *transition):
        self.memory.append(transition)

    def sample(self, batch_size):
        s, a, r, s2, d = zip(*random.sample(self.memory, batch_size))
        return (to_tensor(s), torch.tensor(a).unsqueeze(1), to_tensor(r),
                to_tensor(s2), to_tensor(d))

    def __len__(self):
        return len(self.memory)


def soft_update(target, net, tau):
    for t, p in zip(target.parameters(), net.parameters()):
        t.data.copy_(tau * p.data + (1 - tau) * t.data)


class SAC(BaseAgent):
    def __init__(self, n_obs, n_act, gamma, lr, memory_size=50_000, batch_size=64,
                 learning_starts=1000, tau=0.005, entropy_ratio=0.5):
        self.actor = mlp(n_obs, n_act)                     # pi(a|s)
        self.q1, self.q2 = mlp(n_obs, n_act), mlp(n_obs, n_act)   # 2 critics
        self.q1_target, self.q2_target = copy.deepcopy(self.q1), copy.deepcopy(self.q2)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(list(self.q1.parameters()) +
                                           list(self.q2.parameters()), lr=lr)
        # alpha (entropy weight) is learned so the policy keeps a target amount of randomness
        self.log_alpha = torch.zeros(1, requires_grad=True)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)
        self.target_entropy = entropy_ratio * np.log(n_act)   # max entropy is log(n_act)
        self.memory = ReplayMemory(memory_size)
        self.gamma, self.batch_size, self.tau = gamma, batch_size, tau
        self.learning_starts = learning_starts
        self.policy = self.actor

    def step(self, s, a, r, s2, terminated, truncated):
        self.memory.push(s, a, r, s2, float(terminated))   # only a real terminal state stops bootstrapping
        if len(self.memory) >= self.learning_starts:
            self.learn()

    def learn(self):
        s, a, r, s2, done = self.memory.sample(self.batch_size)
        alpha = self.log_alpha.exp().detach()

        with torch.no_grad():
            logits2 = self.actor(s2)
            probs2, log_probs2 = F.softmax(logits2, 1), F.log_softmax(logits2, 1)
            q_next = torch.min(self.q1_target(s2), self.q2_target(s2))
            v_next = (probs2 * (q_next - alpha * log_probs2)).sum(1)
            target = r + self.gamma * (1 - done) * v_next
        critic_loss = F.mse_loss(self.q1(s).gather(1, a).squeeze(1), target) + \
                      F.mse_loss(self.q2(s).gather(1, a).squeeze(1), target)
        self.critic_opt.zero_grad(); critic_loss.backward(); self.critic_opt.step()

        # ---- actor: maximize E_a[ min Q(s,a) - alpha * log pi(a|s) ]
        logits = self.actor(s)
        probs, log_probs = F.softmax(logits, 1), F.log_softmax(logits, 1)
        with torch.no_grad():
            q = torch.min(self.q1(s), self.q2(s))
        actor_loss = (probs * (alpha * log_probs - q)).sum(1).mean()
        self.actor_opt.zero_grad(); actor_loss.backward(); self.actor_opt.step()

        # ---- alpha: raise it if the policy is less random than the target, lower it otherwise
        entropy = -(probs * log_probs).sum(1).detach()
        alpha_loss = (self.log_alpha * (entropy - self.target_entropy)).mean()
        self.alpha_opt.zero_grad(); alpha_loss.backward(); self.alpha_opt.step()

        soft_update(self.q1_target, self.q1, self.tau)
        soft_update(self.q2_target, self.q2, self.tau)


# ----------------------------------------------------------------------------------------
# DDQN 
# ----------------------------------------------------------------------------------------
class DDQN(BaseAgent):
    def __init__(self, n_obs, n_act, gamma, lr, memory_size=50_000, batch_size=128,
                 eps_decay=10_000, learning_starts=1000, tau=0.005):
        self.q = mlp(n_obs, n_act)
        self.q_target = copy.deepcopy(self.q)
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.memory = ReplayMemory(memory_size)
        self.gamma, self.batch_size, self.tau = gamma, batch_size, tau
        self.eps_decay, self.learning_starts = eps_decay, learning_starts
        self.n_act, self.steps = n_act, 0
        self.policy = self.q

    def act(self, state, greedy=False):
        eps = 0.05 + 0.95 * np.exp(-self.steps / self.eps_decay)
        if not greedy and random.random() < eps:
            return random.randrange(self.n_act)
        with torch.no_grad():
            return int(self.q(to_tensor(state)).argmax())

    def step(self, s, a, r, s2, terminated, truncated):
        self.steps += 1
        self.memory.push(s, a, r, s2, float(terminated))
        if len(self.memory) < self.learning_starts:
            return
        s, a, r, s2, done = self.memory.sample(self.batch_size)
        with torch.no_grad():
            best_a = self.q(s2).argmax(1, keepdim=True)            # online net chooses a'
            q_next = self.q_target(s2).gather(1, best_a).squeeze(1)  # target net evaluates it
            target = r + self.gamma * (1 - done) * q_next
        loss = F.smooth_l1_loss(self.q(s).gather(1, a).squeeze(1), target)
        self.opt.zero_grad(); loss.backward(); self.opt.step()
        soft_update(self.q_target, self.q, self.tau)
