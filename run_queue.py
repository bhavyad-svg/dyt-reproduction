"""Run one or more groups of training jobs, one job per GPU at a time.

    python run_queue.py seeds ladder_gpt --hours 9
    python run_queue.py seeds --dry_run        # only list what would run

* A job is skipped if out/<run>/result.json exists, or if W&B already has a
  finished run with the same name. A new Kaggle session therefore continues
  where the last one stopped.
* No new job is started once --hours have passed, so the session can end cleanly.
* Each job's log goes to logs/<run>.log
"""
import argparse
import os
import queue
import re
import subprocess
import sys
import threading
import time

PROJECT = "dyt-repro-main"
SEEDS = (1, 2, 3)

# Text model: alpha0 = 0.5 plus the learnable embedding scalar (1.450 with seed 1).
# alpha0 = 2 without it is not a usable base: 1.520 with seed 1 but stuck at 2.693 with seed 2.
GPT_A0 = ["--alpha0", "0.5"]
EMB = ["--emb_scale"]
VIT_A0 = ["--alpha0", "0.5"]  # paper default


def ladder(prefix, a0, no_warmup):
    """The removal ladder: each entry changes one thing relative to DyT."""
    dyt = ["--norm", "dyt"] + a0
    return [
        (f"{prefix}_r1",  ["--norm", "r1"]),              # alpha removed
        (f"{prefix}_r1b", ["--norm", "r1b"] + a0),        # alpha frozen
        (f"{prefix}_r2",  ["--norm", "r2"] + a0),         # no gamma / beta
        (f"{prefix}_r3",  ["--norm", "r3"] + a0),         # hardtanh
        (f"{prefix}_r3e", ["--norm", "r3e"] + a0),        # erf with shift
        (f"{prefix}_r3i", ["--norm", "r3i"] + a0),        # identity: affine only
        (f"{prefix}_r4",  dyt + ["--no_final_norm"]),
        (f"{prefix}_r5a", dyt + ["--place", "attn"]),     # DyT only before attention
        (f"{prefix}_r5b", dyt + ["--place", "mlp"]),      # DyT only before the MLP
        (f"{prefix}_r6",  dyt + no_warmup),
        (f"{prefix}_r7",  ["--norm", "none"]),            # no normalization at all
    ]


def seeded(jobs, seeds=SEEDS):
    return [(f"{name}_s{s}", args + ["--seed", str(s)]) for s in seeds for name, args in jobs]


def plus(jobs, extra):
    return [(name, args + extra) for name, args in jobs]


GPT_BASE = [
    ("gpt_ln",           ["--norm", "ln"]),
    ("gpt_dyt_a0.5",     ["--norm", "dyt", "--alpha0", "0.5"]),
    ("gpt_dyt_a2",       ["--norm", "dyt", "--alpha0", "2"]),
    ("gpt_dyt_a0.5_emb", ["--norm", "dyt", "--alpha0", "0.5", "--emb_scale"]),
    ("gpt_ln_emb",       ["--norm", "ln", "--emb_scale"]),  # control: does the scalar help LN too?
]
VIT_BASE = [
    ("vit_ln",  ["--norm", "ln"]),
    ("vit_dyt", ["--norm", "dyt"] + VIT_A0),
]
C100 = ["--dataset", "cifar100"]
FINETUNE = C100 + ["--epochs", "30", "--lr", "3e-4", "--warmup_epochs", "2"]

GROUPS = {
    "seeds": seeded(GPT_BASE) + seeded(VIT_BASE),
    "ladder_gpt": seeded(plus(ladder("gpt", GPT_A0, ["--warmup_iters", "0"]), EMB)),
    "ladder_vit": seeded(ladder("vit", VIT_A0, ["--warmup_epochs", "0"])),
    "alpha0": seeded([(f"gpt_dyt_a{a}_emb", ["--norm", "dyt", "--alpha0", a] + EMB)
                      for a in ("0.1", "1", "2", "4")], seeds=(1,)),
    "lr_prec": seeded([(f"gpt_{n}_lr{lr}_{p}",
                        ["--norm", n, "--lr", lr, "--precision", p] + (GPT_A0 + EMB if n == "dyt" else []))
                       for n in ("ln", "dyt") for lr in ("3e-4", "1e-3", "3e-3") for p in ("fp16", "fp32")
                       if (lr, p) != ("1e-3", "fp16")], seeds=(1,)),  # that cell is already in "seeds"
    # CIFAR-10 model fine-tuned on CIFAR-100, and the same schedule from scratch.
    # The _s<seed> of the source model matches the seed of the fine-tune.
    "transfer": [(f"c100_{n}_{how}_s{s}",
                  FINETUNE + ["--norm", n, "--seed", str(s)] + (VIT_A0 if n == "dyt" else [])
                  + (["--init_from", f"vit_{n}_s{s}"] if how == "ft" else []))
                 for s in SEEDS for n in ("ln", "dyt") for how in ("ft", "scratch")],
    "smoke": seeded([("smoke_ln", ["--norm", "ln"]),
                     ("smoke_dyt", ["--norm", "dyt", "--emb_scale"])], seeds=(1,)),
}
SMOKE_ARGS = ["--n_layer", "2", "--n_head", "2", "--n_embd", "64", "--block_size", "32",
              "--batch_size", "16", "--max_iters", "40", "--eval_interval", "20",
              "--eval_iters", "5", "--warmup_iters", "5", "--precision", "fp32",
              "--data_dir", "/tmp/smoke_data"]


def finished_in_wandb():
    """Names of runs that reached the end (they have a final metric in the summary)."""
    import wandb
    done = set()
    for r in wandb.Api().runs(PROJECT):
        if r.state == "finished" and ("best_val" in r.summary or "final_acc" in r.summary):
            done.add(r.name)
    return done


def main():
    p = argparse.ArgumentParser()
    p.add_argument("groups", nargs="+", choices=list(GROUPS))
    p.add_argument("--hours", type=float, default=11.0)
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--no_wandb", action="store_true")
    a = p.parse_args()
    t0 = time.time()
    smoke = a.groups == ["smoke"]
    use_wandb = not (a.no_wandb or smoke)
    out_dir = "/tmp/smoke_out" if smoke else "out"

    jobs = [j for g in a.groups for j in GROUPS[g]]
    done = finished_in_wandb() if use_wandb else set()
    todo = [j for j in jobs if j[0] not in done
            and not os.path.exists(os.path.join(out_dir, j[0], "result.json"))]
    print(f"{len(jobs)} jobs in {a.groups}: {len(jobs) - len(todo)} already done, {len(todo)} to run", flush=True)
    if a.dry_run:
        for name, args in todo:
            print(" ", name, " ".join(args))
        return

    if smoke:
        devices = ["cpu", "cpu"]
    else:
        import torch
        devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
        if not devices:
            sys.exit("no GPU: turn on GPU T4 x2 first")
    # download each dataset once, before two jobs can try to do it together
    from train_gpt import load_data
    load_data("/tmp/smoke_data" if smoke else "data")
    is_vit = lambda n: re.match(r"vit|c100", n) is not None
    if any(is_vit(n) for n, _ in todo):
        from train_vit import load_cifar
        for ds in {"cifar100" if n.startswith("c100") else "cifar10" for n, _ in todo if is_vit(n)}:
            load_cifar(ds, "data")

    os.makedirs("logs", exist_ok=True)
    q = queue.Queue()
    for job in todo:
        q.put(job)
    lock = threading.Lock()
    failed = []

    def say(msg):
        with lock:
            print(time.strftime("%H:%M:%S"), msg, flush=True)

    def worker(dev):
        while time.time() - t0 < a.hours * 3600:
            try:
                name, args = q.get_nowait()
            except queue.Empty:
                return
            script = "train_vit.py" if is_vit(name) else "train_gpt.py"
            cmd = [sys.executable, "-u", script, "--run_name", name,
                   "--device", dev, "--out_dir", out_dir] + args
            cmd += SMOKE_ARGS if smoke else []
            cmd += ["--wandb", "--wandb_project", PROJECT] if use_wandb else []
            say(f"start {name} on {dev}")
            with open(f"logs/{name}.log", "w") as log:
                rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
            lines = open(f"logs/{name}.log").read().strip().splitlines()
            res = [l for l in lines if l.startswith(f"[{name}]")][-1:] or lines[-1:] or [""]
            say(f"done  {name} (exit {rc}): {res[0]}")
            if rc:
                failed.append(name)
                say("\n".join(lines[-15:]))

    threads = [threading.Thread(target=worker, args=(d,)) for d in devices]
    [t.start() for t in threads]
    [t.join() for t in threads]
    say(f"QUEUE ENDED: {q.qsize()} jobs not started, {len(failed)} failed {failed}")


if __name__ == "__main__":
    main()
