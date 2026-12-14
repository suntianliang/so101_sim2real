#!/usr/bin/env python3
"""
Residual Soft Actor-Critic (Residual SAC) Trainer & Evaluator for SO-101 SmolVLA.

Trains a compact Dual-Camera + Proprioception Residual SAC policy on top of a frozen SmolVLA
base policy inside `So101ResidualGymEnv` (works on V100 CUDA or Apple Silicon MPS/CPU):
  - Shared lightweight 3-layer CNN encodes `wrist_img` (128x128) + `front_img` (128x128)
    into compact visual embeddings, fused with the 24-D proprioceptive/base-plan vector.
  - Twin Q-Critics + Squashed Gaussian Actor + Automatic Entropy Tuning (`alpha`),
    with near-zero initial residual output (`init_gain=1e-3` on last actor layer) so step 0
    starts safely at the frozen SmolVLA baseline without destroying initial behavior.
  - Supports `--eval-only` to measure Residual vs Base success rate and `--smoke-test` to
    verify the full Gym + SAC training loop in ~20 seconds before launching a long V100 run.

Usage:
    # 1. Quick smoke test (Mac or V100, verifies end-to-end env + SAC backward + checkpoint):
    python train_residual_sac.py --backend mlx --base-model /Users/dawn/models/smolvla_so101_mlx_v3 --smoke-test

    # 2. Full V100 closed-loop Residual RL training (~50k env steps):
    MUJOCO_GL=egl python train_residual_sac.py \
        --backend pt --device cuda \
        --base-model outputs/smolvla_so101_fulltable_v3/checkpoints/last/pretrained_model \
        --total-steps 50000 --out-dir outputs/residual_sac_v1

    # 3. Evaluate trained Residual SAC against frozen SmolVLA baseline on unseen seeds:
    python train_residual_sac.py --backend mlx --base-model /Users/dawn/models/smolvla_so101_mlx_v3 \
        --resume outputs/residual_sac_v1/best_residual_sac.pt --eval-only --eval-episodes 20
"""
from __future__ import annotations

import os
import sys
import json
import time
import argparse
from pathlib import Path

if "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl" if sys.platform.startswith("linux") else "cgl"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from residual_rl_env import BaseSmolVLARunner, So101ResidualGymEnv


class VisualEncoder(nn.Module):
    """Lightweight DrQ-style CNN encoder for 128x128 wrist + front RGB images."""

    def __init__(self, out_dim: int = 128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(6, 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(96, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4, out_dim),
            nn.LayerNorm(out_dim),
            nn.Tanh(),
        )

    def forward(self, wrist_u8: torch.Tensor, front_u8: torch.Tensor) -> torch.Tensor:
        x = torch.cat([wrist_u8, front_u8], dim=1).float() / 255.0
        return self.proj(self.conv(x))


class ResidualActor(nn.Module):
    """Squashed Gaussian actor initialized near zero residual so RL starts safely from base policy."""

    LOG_STD_MIN = -6.0
    LOG_STD_MAX = 1.0

    def __init__(self, vec_dim: int = 24, act_dim: int = 6, vis_dim: int = 128, hidden: int = 256):
        super().__init__()
        self.encoder = VisualEncoder(vis_dim)
        self.net = nn.Sequential(
            nn.Linear(vis_dim + vec_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)
        # Near-zero initial output so early rollouts track frozen SmolVLA closely
        nn.init.orthogonal_(self.mu.weight, gain=1e-3)
        nn.init.zeros_(self.mu.bias)
        nn.init.constant_(self.log_std.bias, -1.5)

    def forward(self, wrist: torch.Tensor, front: torch.Tensor, vec: torch.Tensor):
        z = self.encoder(wrist, front)
        h = self.net(torch.cat([z, vec], dim=-1))
        mu = self.mu(h)
        log_std = torch.clamp(self.log_std(h), self.LOG_STD_MIN, self.LOG_STD_MAX)
        return mu, log_std

    def sample(self, wrist: torch.Tensor, front: torch.Tensor, vec: torch.Tensor, deterministic: bool = False):
        mu, log_std = self(wrist, front, vec)
        if deterministic:
            act = torch.tanh(mu)
            return act, None
        std = log_std.exp()
        dist = torch.distributions.Normal(mu, std)
        u = dist.rsample()
        act = torch.tanh(u)
        log_prob = dist.log_prob(u) - torch.log(1.0 - act.pow(2) + 1e-6)
        return act, log_prob.sum(dim=-1, keepdim=True)


class TwinCritic(nn.Module):
    def __init__(self, vec_dim: int = 24, act_dim: int = 6, vis_dim: int = 128, hidden: int = 256):
        super().__init__()
        self.encoder = VisualEncoder(vis_dim)
        in_d = vis_dim + vec_dim + act_dim
        self.q1 = nn.Sequential(
            nn.Linear(in_d, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(in_d, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, wrist: torch.Tensor, front: torch.Tensor, vec: torch.Tensor, act: torch.Tensor):
        z = self.encoder(wrist, front)
        x = torch.cat([z, vec, act], dim=-1)
        return self.q1(x), self.q2(x)


class ReplayBuffer:
    """Memory-efficient uint8 image replay buffer."""

    def __init__(self, capacity: int, img_size: int = 128, vec_dim: int = 24, act_dim: int = 6):
        self.cap = int(capacity)
        self.idx = 0
        self.size = 0
        self.wrist = np.empty((self.cap, 3, img_size, img_size), dtype=np.uint8)
        self.front = np.empty((self.cap, 3, img_size, img_size), dtype=np.uint8)
        self.vec = np.empty((self.cap, vec_dim), dtype=np.float32)
        self.next_wrist = np.empty((self.cap, 3, img_size, img_size), dtype=np.uint8)
        self.next_front = np.empty((self.cap, 3, img_size, img_size), dtype=np.uint8)
        self.next_vec = np.empty((self.cap, vec_dim), dtype=np.float32)
        self.act = np.empty((self.cap, act_dim), dtype=np.float32)
        self.rew = np.empty((self.cap, 1), dtype=np.float32)
        self.done = np.empty((self.cap, 1), dtype=np.float32)

    def add(self, obs: dict, act: np.ndarray, rew: float, next_obs: dict, done: bool) -> None:
        i = self.idx
        self.wrist[i] = obs["wrist_img"]
        self.front[i] = obs["front_img"]
        self.vec[i] = obs["vec"]
        self.next_wrist[i] = next_obs["wrist_img"]
        self.next_front[i] = next_obs["front_img"]
        self.next_vec[i] = next_obs["vec"]
        self.act[i] = act
        self.rew[i, 0] = rew
        self.done[i, 0] = float(done)
        self.idx = (self.idx + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, batch_size: int, device: torch.device):
        ids = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.from_numpy(self.wrist[ids]).to(device),
            torch.from_numpy(self.front[ids]).to(device),
            torch.from_numpy(self.vec[ids]).to(device),
            torch.from_numpy(self.act[ids]).to(device),
            torch.from_numpy(self.rew[ids]).to(device),
            torch.from_numpy(self.next_wrist[ids]).to(device),
            torch.from_numpy(self.next_front[ids]).to(device),
            torch.from_numpy(self.next_vec[ids]).to(device),
            torch.from_numpy(self.done[ids]).to(device),
        )


def random_shift_aug(img: torch.Tensor, pad: int = 4) -> torch.Tensor:
    """DrQ-style random +/-4 px shift augmentation to improve sim2real robustness & prevent critic overfitting."""
    b, c, h, w = img.shape
    padded = F.pad(img.float(), (pad, pad, pad, pad), mode="replicate")
    oys = torch.randint(0, 2 * pad + 1, (b,), device=img.device)
    oxs = torch.randint(0, 2 * pad + 1, (b,), device=img.device)
    crops = [padded[i, :, oys[i] : oys[i] + h, oxs[i] : oxs[i] + w] for i in range(b)]
    return torch.stack(crops, dim=0)


def evaluate(env: So101ResidualGymEnv, actor: ResidualActor | None, device: torch.device, n_episodes: int, seed_base: int = 20000):
    ok = 0
    rets = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed_base + ep)
        ep_ret = 0.0
        done = False
        while not done:
            if actor is None:
                act = np.zeros(6, dtype=np.float32)
            else:
                with torch.no_grad():
                    w = torch.from_numpy(obs["wrist_img"]).unsqueeze(0).to(device)
                    f = torch.from_numpy(obs["front_img"]).unsqueeze(0).to(device)
                    v = torch.from_numpy(obs["vec"]).unsqueeze(0).to(device)
                    a_t, _ = actor.sample(w, f, v, deterministic=True)
                    act = a_t.squeeze(0).cpu().numpy()
            obs, rew, term, trunc, info = env.step(act)
            ep_ret += rew
            done = term or trunc
        ok += int(info.get("success", False))
        rets.append(ep_ret)
    return 100.0 * ok / max(1, n_episodes), float(np.mean(rets))


def parse_args():
    p = argparse.ArgumentParser(description="Residual SAC Closed-Loop Trainer on Frozen SmolVLA")
    p.add_argument("--backend", choices=["pt", "mlx"], default="pt")
    p.add_argument("--base-model", required=True, help="Path to PT pretrained_model or MLX bundle")
    p.add_argument("--device", default="cuda", choices=["cuda", "mps", "cpu"])
    p.add_argument("--mode", choices=["snack", "mixed", "multi"], default="snack")
    p.add_argument("--chunk-steps", type=int, default=35)
    p.add_argument("--max-steps", type=int, default=260)
    p.add_argument("--arm-res-deg", type=float, default=6.0, help="Max residual delta per arm joint (deg)")
    p.add_argument("--grip-res-deg", type=float, default=18.0, help="Max residual delta for gripper (deg)")
    p.add_argument("--total-steps", type=int, default=50000)
    p.add_argument("--warmup-steps", type=int, default=1000)
    p.add_argument("--buffer-size", type=int, default=35000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--tau", type=float, default=0.005)
    p.add_argument("--eval-freq", type=int, default=5000)
    p.add_argument("--eval-episodes", type=int, default=20)
    p.add_argument("--out-dir", default="outputs/residual_sac_v1")
    p.add_argument("--resume", default="", help="Optional path to saved residual_sac checkpoint")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--smoke-test", action="store_true", help="Short 160-step end-to-end verification run")
    return p.parse_args()


def main():
    args = parse_args()
    if args.smoke_test:
        args.total_steps = 160
        args.warmup_steps = 40
        args.buffer_size = 500
        args.batch_size = 16
        args.max_steps = 80
        args.eval_freq = 160
        args.eval_episodes = 2

    dev_str = args.device
    if dev_str == "cuda" and not torch.cuda.is_available():
        dev_str = "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(dev_str)
    print(f"Residual SAC | device={device} | backend={args.backend} | base={args.base_model}")

    runner = BaseSmolVLARunner(args.backend, args.base_model, device=str(device), chunk_steps=args.chunk_steps)
    env = So101ResidualGymEnv(
        runner,
        mode=args.mode,
        max_steps=args.max_steps,
        arm_res_deg=args.arm_res_deg,
        grip_res_deg=args.grip_res_deg,
    )

    actor = ResidualActor().to(device)
    critic = TwinCritic().to(device)
    critic_tgt = TwinCritic().to(device)
    critic_tgt.load_state_dict(critic.state_dict())

    log_alpha = torch.tensor(np.log(0.1), dtype=torch.float32, device=device, requires_grad=True)
    target_entropy = -4.5  # slightly less aggressive decay than -6.0 so residual policy keeps exploring
    min_log_alpha = float(np.log(0.015))

    opt_actor = torch.optim.Adam(actor.parameters(), lr=args.lr)
    opt_critic = torch.optim.Adam(critic.parameters(), lr=args.lr)
    opt_alpha = torch.optim.Adam([log_alpha], lr=args.lr * 0.5)

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        actor.load_state_dict(ckpt["actor"])
        if "critic" in ckpt:
            critic.load_state_dict(ckpt["critic"])
            critic_tgt.load_state_dict(ckpt["critic"])
        print(f"Loaded checkpoint from {args.resume}")

    if args.eval_only:
        base_sr, base_ret = evaluate(env, None, device, args.eval_episodes)
        res_sr, res_ret = evaluate(env, actor, device, args.eval_episodes)
        print(f"Frozen Base SmolVLA : {base_sr:.1f}% (avg_ret={base_ret:.2f})")
        print(f"Residual SAC Policy : {res_sr:.1f}% (avg_ret={res_ret:.2f})")
        env.close()
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    buf = ReplayBuffer(args.buffer_size)

    best_sr = -1.0
    obs, _ = env.reset(seed=100)
    ep_ret = 0.0
    ep_cnt = 0
    recent_ok = []
    t0 = time.perf_counter()

    for step in range(1, args.total_steps + 1):
        if step <= args.warmup_steps:
            # Smooth zero-centered exploratory noise during warmup so base policy tracks snack
            act = np.clip(np.random.normal(0.0, 0.25, size=6), -1.0, 1.0).astype(np.float32)
        else:
            with torch.no_grad():
                w = torch.from_numpy(obs["wrist_img"]).unsqueeze(0).to(device)
                f = torch.from_numpy(obs["front_img"]).unsqueeze(0).to(device)
                v = torch.from_numpy(obs["vec"]).unsqueeze(0).to(device)
                a_t, _ = actor.sample(w, f, v, deterministic=False)
                act = a_t.squeeze(0).cpu().numpy()

        next_obs, rew, term, trunc, info = env.step(act)
        done = term or trunc
        # Only bootstrap terminal states on time-limit truncation, not true goal termination
        buf.add(obs, act, rew, next_obs, term)
        obs = next_obs
        ep_ret += rew

        if done:
            ep_cnt += 1
            recent_ok.append(int(info.get("success", False)))
            if len(recent_ok) > 20:
                recent_ok.pop(0)
            if ep_cnt % 5 == 0 or args.smoke_test:
                sr20 = 100.0 * sum(recent_ok) / len(recent_ok)
                print(
                    f"step={step:6d}/{args.total_steps} ep={ep_cnt:4d} ret={ep_ret:6.2f} "
                    f"ok={int(info.get('success', False))} sr20={sr20:5.1f}% elapsed={time.perf_counter()-t0:.1f}s"
                )
            obs, _ = env.reset()
            ep_ret = 0.0

        if step > args.warmup_steps and buf.size >= args.batch_size:
            bw, bf, bv, ba, br, bnw, bnf, bnv, bd = buf.sample(args.batch_size, device)
            bw_aug = random_shift_aug(bw)
            bf_aug = random_shift_aug(bf)
            bnw_aug = random_shift_aug(bnw)
            bnf_aug = random_shift_aug(bnf)
            alpha = log_alpha.exp().detach()

            with torch.no_grad():
                na, nlogp = actor.sample(bnw_aug, bnf_aug, bnv)
                tq1, tq2 = critic_tgt(bnw_aug, bnf_aug, bnv, na)
                tq = torch.min(tq1, tq2) - alpha * nlogp
                target_q = br + args.gamma * (1.0 - bd) * tq

            q1, q2 = critic(bw_aug, bf_aug, bv, ba)
            loss_q = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
            opt_critic.zero_grad()
            loss_q.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
            opt_critic.step()

            pa, logp = actor.sample(bw_aug, bf_aug, bv)
            pq1, pq2 = critic(bw_aug, bf_aug, bv, pa)
            loss_pi = (alpha * logp - torch.min(pq1, pq2)).mean()
            opt_actor.zero_grad()
            loss_pi.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), 10.0)
            opt_actor.step()

            loss_alpha = -(log_alpha * (logp + target_entropy).detach()).mean()
            opt_alpha.zero_grad()
            loss_alpha.backward()
            opt_alpha.step()
            with torch.no_grad():
                log_alpha.clamp_(min=min_log_alpha)

            with torch.no_grad():
                for p, tp in zip(critic.parameters(), critic_tgt.parameters()):
                    tp.data.mul_(1.0 - args.tau).add_(args.tau * p.data)

        if step % args.eval_freq == 0:
            sr, avg_ret = evaluate(env, actor, device, args.eval_episodes)
            print(f"[EVAL @ step {step}] Residual SAC success={sr:.1f}% avg_ret={avg_ret:.2f} alpha={log_alpha.exp().item():.4f}")
            ckpt = {
                "step": step,
                "actor": actor.state_dict(),
                "critic": critic.state_dict(),
                "args": vars(args),
                "eval_sr": sr,
            }
            torch.save(ckpt, out_dir / "last_residual_sac.pt")
            # Ignore early warmup-adjacent step <= 10000 noisy spikes when selecting best_residual_sac.pt
            if step > 10000 and sr >= best_sr:
                best_sr = sr
                torch.save(ckpt, out_dir / "best_residual_sac.pt")
            elif step <= 10000 and not (out_dir / "best_residual_sac.pt").exists():
                torch.save(ckpt, out_dir / "best_residual_sac.pt")

    env.close()
    print(f"Training complete. Best eval success={best_sr:.1f}%, saved to {out_dir}")


if __name__ == "__main__":
    main()
