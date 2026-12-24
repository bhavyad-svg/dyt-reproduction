"""Train nanoGPT-style char model on Tiny Shakespeare with any norm variant.

Defaults reproduce nanoGPT's train_shakespeare_char.py (reference best val
loss 1.4697). Example:

    python train_gpt.py --norm ln  --seed 1 --run_name gpt_ln_s1
    python train_gpt.py --norm dyt --seed 1 --run_name gpt_dyt_s1 --wandb
"""
import argparse
import json
import math
import os
import time
import urllib.request

import numpy as np
import torch

from gpt import GPT, GPTConfig
from dyt import DyT, LayerNorm, ALL_KINDS

DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--norm", default="ln", choices=ALL_KINDS)
    p.add_argument("--alpha0", type=float, default=0.5)
    p.add_argument("--place", default="both", choices=["both", "attn", "mlp"])
    p.add_argument("--no_final_norm", action="store_true")
    p.add_argument("--emb_scale", action="store_true")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--precision", default="fp16", choices=["fp16", "fp32"])
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min_lr", type=float, default=1e-4)
    p.add_argument("--warmup_iters", type=int, default=100)
    p.add_argument("--max_iters", type=int, default=5000)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--block_size", type=int, default=256)
    p.add_argument("--n_layer", type=int, default=6)
    p.add_argument("--n_head", type=int, default=6)
    p.add_argument("--n_embd", type=int, default=384)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--eval_interval", type=int, default=250)
    p.add_argument("--eval_iters", type=int, default=200)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out_dir", default="out")
    p.add_argument("--run_name", default=None)
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--wandb_project", default="dyt-repro")
    p.add_argument("--device", default="auto")
    return p.parse_args()


def load_data(data_dir):
    os.makedirs(data_dir, exist_ok=True)
    path = os.path.join(data_dir, "input.txt")
    if not os.path.exists(path):
        urllib.request.urlretrieve(DATA_URL, path)
    text = open(path, "r", encoding="utf-8").read()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = np.array([stoi[c] for c in text], dtype=np.int64)
    n = int(0.9 * len(data))  # same 90/10 split as nanoGPT
    return data[:n], data[n:], chars


def lr_at(it, a):
    if it < a.warmup_iters:
        return a.lr * (it + 1) / (a.warmup_iters + 1)
    if it > a.max_iters:
        return a.min_lr
    r = (it - a.warmup_iters) / max(1, a.max_iters - a.warmup_iters)
    return a.min_lr + 0.5 * (1.0 + math.cos(math.pi * r)) * (a.lr - a.min_lr)


@torch.no_grad()
def probe_alpha(model, x):
    """alpha vs 1/std of each DyT layer's input (the paper's Fig. alpha-tracking)."""
    stats, hooks = {}, []
    for name, m in model.named_modules():
        if isinstance(m, DyT) and getattr(m, "use_alpha", False):
            hooks.append(m.register_forward_hook(
                lambda mod, inp, out, n=name: stats.__setitem__(n, inp[0].float().std().item())))
    was_training = model.training
    model.eval()
    model(x)
    model.train(was_training)
    for h in hooks:
        h.remove()
    out = {}
    for name, m in model.named_modules():
        if name in stats:
            out[f"alpha/{name}"] = m.alpha.item()
            out[f"inv_std/{name}"] = 1.0 / max(stats[name], 1e-8)
    return out


def main():
    a = get_args()
    run = a.run_name or f"gpt_{a.norm}_s{a.seed}"
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    is_cuda = device.startswith("cuda")
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    if is_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    train_np, val_np, chars = load_data(a.data_dir)
    train_d, val_d = torch.from_numpy(train_np).to(device), torch.from_numpy(val_np).to(device)

    def get_batch(split):
        d = train_d if split == "train" else val_d
        ix = torch.randint(len(d) - a.block_size - 1, (a.batch_size,), device=device)
        x = torch.stack([d[i:i + a.block_size] for i in ix])
        y = torch.stack([d[i + 1:i + 1 + a.block_size] for i in ix])
        return x, y

    cfg = GPTConfig(block_size=a.block_size, vocab_size=len(chars), n_layer=a.n_layer,
                    n_head=a.n_head, n_embd=a.n_embd, dropout=a.dropout, norm=a.norm,
                    alpha0=a.alpha0, final_norm=not a.no_final_norm, place=a.place, emb_scale=a.emb_scale)
    model = GPT(cfg).to(device)
    n_params = model.num_params()
    print(f"[{run}] params: {n_params/1e6:.2f}M  device={device}  precision={a.precision}")

    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    nodecay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": a.weight_decay},
         {"params": nodecay, "weight_decay": 0.0}],
        lr=a.lr, betas=(0.9, 0.99), fused=(is_cuda))

    use_amp = a.precision == "fp16" and is_cuda
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    amp_ctx = (lambda: torch.autocast("cuda", dtype=torch.float16)) if use_amp else (lambda: torch.autocast("cpu", enabled=False))
    fwd = torch.compile(model) if a.compile else model

    @torch.no_grad()
    def estimate_loss():
        model.eval()
        out = {}
        for split in ("train", "val"):
            losses = torch.zeros(a.eval_iters)
            for k in range(a.eval_iters):
                x, y = get_batch(split)
                with amp_ctx():
                    _, loss = fwd(x, y)
                losses[k] = loss.item()
            out[split] = losses.mean().item()
        model.train()
        return out

    if a.wandb:
        import wandb
        wandb.init(project=a.wandb_project, name=run, config=vars(a) | {"n_params": n_params})

    os.makedirs(os.path.join(a.out_dir, run), exist_ok=True)
    result = dict(run=run, args=vars(a), n_params=n_params, best_val=float("inf"),
                  diverged=False, diverged_at=None, history=[])
    best_val, t0, t_step = float("inf"), time.time(), 0.0
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    x, y = get_batch("train")
    for it in range(a.max_iters + 1):
        lr = lr_at(it, a)
        for g in opt.param_groups:
            g["lr"] = lr

        if it % a.eval_interval == 0:
            losses = estimate_loss()
            rec = dict(iter=it, train_loss=losses["train"], val_loss=losses["val"], lr=lr)
            rec.update(probe_alpha(model, x))
            result["history"].append(rec)
            print(f"[{run}] iter {it}: train {losses['train']:.4f}  val {losses['val']:.4f}")
            if a.wandb:
                wandb.log(rec, step=it)
            if math.isfinite(losses["val"]) and losses["val"] < best_val:
                best_val = losses["val"]
                result["best_val"] = best_val
                torch.save({"model": model.state_dict(), "config": cfg.__dict__, "chars": chars,
                            "iter": it, "val_loss": best_val},
                           os.path.join(a.out_dir, run, "best.pt"))
        if it == a.max_iters:
            break

        ts = time.time()
        with amp_ctx():
            _, loss = fwd(x, y)
        x, y = get_batch("train")  # prefetch next batch while backward runs
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        if is_cuda:
            torch.cuda.synchronize(device)
        t_step += time.time() - ts

        lv = loss.item()
        if not math.isfinite(lv):  # record divergence as an outcome, do not tune it away
            result["diverged"], result["diverged_at"] = True, it
            print(f"[{run}] DIVERGED at iter {it}")
            if a.wandb:
                wandb.log({"diverged": 1}, step=it)
            break
        if a.wandb and it % 10 == 0:
            wandb.log({"loss": lv, "grad_norm": float(gnorm)}, step=it)

    result["train_time_s"] = time.time() - t0
    result["ms_per_step"] = 1000 * t_step / max(1, it)
    result["peak_mem_mb"] = torch.cuda.max_memory_allocated(device) / 2**20 if is_cuda else None
    with open(os.path.join(a.out_dir, run, "result.json"), "w") as f:
        json.dump(result, f, indent=1)
    print(f"[{run}] best val {result['best_val']:.4f}  time {result['train_time_s']/60:.1f} min  "
          f"{result['ms_per_step']:.1f} ms/step  diverged={result['diverged']}")
    if a.wandb:
        wandb.summary.update({k: result[k] for k in ("best_val", "diverged", "ms_per_step", "train_time_s")})
        try:  # keep the model + results in W&B so a dead Kaggle session cannot lose them
            art = wandb.Artifact(f"{run}-files", type="model")
            for fn in ("best.pt", "result.json"):
                fp = os.path.join(a.out_dir, run, fn)
                if os.path.exists(fp):
                    art.add_file(fp)
            wandb.log_artifact(art)
        except Exception as e:
            print(f"[{run}] artifact upload failed: {e}")
        wandb.finish()


if __name__ == "__main__":
    main()
