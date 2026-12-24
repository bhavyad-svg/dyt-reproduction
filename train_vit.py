"""Train the tiny ViT on CIFAR-10 (or CIFAR-100) with any norm variant.

    python train_vit.py --norm ln  --seed 1 --run_name vit_ln_s1
    python train_vit.py --norm dyt --seed 1 --run_name vit_dyt_s1 --wandb

AdamW, cosine schedule with linear warm-up, random-crop + flip (done on the GPU
so the data loader is never the bottleneck), fp16 autocast + grad scaler,
gradient clipping 1.0 for every variant.
"""
import argparse
import json
import math
import os
import time

import torch
import torch.nn.functional as F

from dyt import ALL_KINDS
from train_gpt import probe_alpha
from vit import ViT, ViTConfig

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--norm", default="ln", choices=ALL_KINDS)
    p.add_argument("--alpha0", type=float, default=0.5)
    p.add_argument("--place", default="both", choices=["both", "attn", "mlp"])
    p.add_argument("--no_final_norm", action="store_true")
    p.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100"])
    p.add_argument("--init_from", default=None,
                   help="run name whose final weights to start from (all but the classifier head)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--precision", default="fp16", choices=["fp16", "fp32"])
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min_lr", type=float, default=1e-5)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--warmup_epochs", type=float, default=5)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--fake_data", action="store_true", help="random tensors, for CPU smoke tests")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out_dir", default="out")
    p.add_argument("--run_name", default=None)
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--wandb_project", default="dyt-repro")
    p.add_argument("--device", default="auto")
    return p.parse_args()


def load_cifar(name, data_dir, fake=False):
    """Returns uint8 tensors (N,3,32,32) and int64 labels for train and test."""
    if fake:
        g = torch.Generator().manual_seed(0)
        n_cls = 100 if name == "cifar100" else 10
        mk = lambda n: (torch.randint(0, 256, (n, 3, 32, 32), dtype=torch.uint8, generator=g),
                        torch.randint(0, n_cls, (n,), generator=g))
        return mk(1024), mk(256), n_cls
    import torchvision
    cls = torchvision.datasets.CIFAR100 if name == "cifar100" else torchvision.datasets.CIFAR10
    tr, te = cls(data_dir, train=True, download=True), cls(data_dir, train=False, download=True)
    conv = lambda d: (torch.from_numpy(d.data).permute(0, 3, 1, 2).contiguous(), torch.tensor(d.targets))
    return conv(tr), conv(te), (100 if name == "cifar100" else 10)


def load_pretrained(model, run, out_dir, project):
    """Copy every weight except the head from a finished run (local file, else its W&B artifact)."""
    path = os.path.join(out_dir, run, "final.pt")
    if not os.path.exists(path):
        import wandb
        d = wandb.Api().artifact(f"{project}/{run}-files:latest").download(os.path.join(out_dir, f"_src_{run}"))
        path = os.path.join(d, "final.pt")
    sd = {k: v for k, v in torch.load(path, map_location="cpu")["model"].items() if not k.startswith("head.")}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if unexpected or set(missing) != {"head.weight", "head.bias"}:
        raise RuntimeError(f"{run} does not match this model: missing {missing}, unexpected {unexpected}")
    print(f"loaded {len(sd)} tensors from {path}", flush=True)


def normalize(x_uint8, device):
    m = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    s = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    return (x_uint8.float() / 255.0 - m) / s


def augment(x):
    """Random crop (pad 4) + horizontal flip, per-sample, on the GPU. x: float (B,3,32,32)."""
    B = x.size(0)
    padded = F.pad(x, (4, 4, 4, 4))
    i = torch.randint(0, 9, (B,), device=x.device)
    j = torch.randint(0, 9, (B,), device=x.device)
    base = torch.arange(32, device=x.device)
    rows, cols = (i[:, None] + base)[:, :, None], (j[:, None] + base)[:, None, :]
    out = padded[torch.arange(B, device=x.device)[:, None, None], :, rows, cols].permute(0, 3, 1, 2)
    flip = torch.rand(B, device=x.device) < 0.5
    return torch.where(flip[:, None, None, None], out.flip(3), out)


def lr_at(step, steps_per_epoch, a):
    total, warm = a.epochs * steps_per_epoch, a.warmup_epochs * steps_per_epoch
    if step < warm:
        return a.lr * (step + 1) / (warm + 1)
    r = (step - warm) / max(1, total - warm)
    return a.min_lr + 0.5 * (1 + math.cos(math.pi * r)) * (a.lr - a.min_lr)


def main():
    a = get_args()
    run = a.run_name or f"vit_{a.norm}_s{a.seed}"
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    is_cuda = device.startswith("cuda")
    torch.manual_seed(a.seed)
    if is_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    (xtr, ytr), (xte, yte), n_cls = load_cifar(a.dataset, a.data_dir, a.fake_data)
    xtr, ytr, xte, yte = xtr.to(device), ytr.to(device), xte.to(device), yte.to(device)

    cfg = ViTConfig(n_classes=n_cls, norm=a.norm, alpha0=a.alpha0,
                    final_norm=not a.no_final_norm, place=a.place)
    model = ViT(cfg)
    if a.init_from:
        load_pretrained(model, a.init_from, a.out_dir, a.wandb_project)
    model = model.to(device)
    n_params = model.num_params()
    print(f"[{run}] params: {n_params/1e6:.2f}M  device={device}  precision={a.precision}", flush=True)

    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    nodecay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.weight_decay},
                             {"params": nodecay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.999), fused=is_cuda)
    use_amp = a.precision == "fp16" and is_cuda
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    amp_ctx = (lambda: torch.autocast("cuda", dtype=torch.float16)) if use_amp else (lambda: torch.autocast("cpu", enabled=False))
    fwd = torch.compile(model) if a.compile else model

    if a.wandb:
        import wandb
        wandb.init(project=a.wandb_project, name=run, config=vars(a) | {"n_params": n_params})

    @torch.no_grad()
    def evaluate():
        model.eval()
        correct, loss_sum = 0, 0.0
        for k in range(0, len(xte), 500):
            xb, yb = normalize(xte[k:k + 500], device), yte[k:k + 500]
            with amp_ctx():
                out = fwd(xb)
            loss_sum += F.cross_entropy(out.float(), yb, reduction="sum").item()
            correct += (out.argmax(1) == yb).sum().item()
        model.train()
        return correct / len(xte), loss_sum / len(xte)

    os.makedirs(os.path.join(a.out_dir, run), exist_ok=True)
    result = dict(run=run, args=vars(a), n_params=n_params, final_acc=None, best_acc=0.0,
                  diverged=False, diverged_at=None, history=[])
    spe = len(xtr) // a.batch_size
    step, t0, t_train = 0, time.time(), 0.0
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(1, a.epochs + 1):
        perm = torch.randperm(len(xtr), device=device)
        tl, tc, tn = 0.0, 0, 0
        te0 = time.time()
        for b in range(spe):
            idx = perm[b * a.batch_size:(b + 1) * a.batch_size]
            xb, yb = augment(normalize(xtr[idx], device)), ytr[idx]
            for g in opt.param_groups:
                g["lr"] = lr_at(step, spe, a)
            with amp_ctx():
                out = fwd(xb)
                loss = F.cross_entropy(out.float(), yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            step += 1
            lv = loss.item()
            if not math.isfinite(lv):
                result["diverged"], result["diverged_at"] = True, epoch
                break
            tl += lv * len(yb)
            tc += (out.argmax(1) == yb).sum().item()
            tn += len(yb)
        if is_cuda:
            torch.cuda.synchronize(device)
        t_train += time.time() - te0
        if result["diverged"]:
            print(f"[{run}] DIVERGED in epoch {epoch}", flush=True)
            if a.wandb:
                wandb.log({"diverged": 1, "epoch": epoch})
            break
        acc, vloss = evaluate()
        rec = dict(epoch=epoch, train_loss=tl / tn, train_acc=tc / tn, test_acc=acc,
                   test_loss=vloss, lr=opt.param_groups[0]["lr"])
        rec.update(probe_alpha(model, normalize(xte[:256], device)))
        result["history"].append(rec)
        result["best_acc"] = max(result["best_acc"], acc)
        result["final_acc"] = acc
        print(f"[{run}] epoch {epoch}/{a.epochs}: train {rec['train_loss']:.3f}  test acc {acc:.4f}  "
              f"({(time.time()-te0):.0f}s)", flush=True)
        if a.wandb:
            wandb.log(rec, step=epoch)

    torch.save({"model": model.state_dict(), "config": cfg.__dict__, "kind": "vit",
                "dataset": a.dataset}, os.path.join(a.out_dir, run, "final.pt"))
    result["train_time_s"] = time.time() - t0
    result["s_per_epoch"] = t_train / max(1, len(result["history"]))
    result["peak_mem_mb"] = torch.cuda.max_memory_allocated(device) / 2**20 if is_cuda else None
    with open(os.path.join(a.out_dir, run, "result.json"), "w") as f:
        json.dump(result, f, indent=1)
    print(f"[{run}] final acc {result['final_acc']}  best {result['best_acc']:.4f}  "
          f"time {result['train_time_s']/60:.1f} min  diverged={result['diverged']}", flush=True)
    if a.wandb:
        wandb.summary.update({"final_acc": result["final_acc"], "best_acc": result["best_acc"],
                              "diverged": result["diverged"], "s_per_epoch": result["s_per_epoch"]})
        try:
            art = wandb.Artifact(f"{run}-files", type="model")
            for fn in ("final.pt", "result.json"):
                fp = os.path.join(a.out_dir, run, fn)
                if os.path.exists(fp):
                    art.add_file(fp)
            wandb.log_artifact(art)
        except Exception as e:
            print(f"[{run}] artifact upload failed: {e}")
        wandb.finish()


if __name__ == "__main__":
    main()
