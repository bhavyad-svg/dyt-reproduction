"""Run a named group of training jobs across all GPUs, one job per GPU at a time.

    python run_queue.py baseline

* The cell BLOCKS until every job is done, so clicking it twice cannot start
  duplicate runs.
* A job whose out/<run>/result.json already exists is skipped, so after a
  crashed or restarted session you just run the same line again.
* Each job's log goes to logs/<run>.log
"""
import os
import queue
import subprocess
import sys
import threading
import time

PROJECT = "dyt-repro-main"

GROUPS = {
    # LN reference, faithful DyT (alpha0=0.5, expected to stall), then the two
    # fixes the proposal names for challenge 3: larger alpha0, then the sqrt(d) embedding scalar.
    "baseline": [
        ("gpt_ln_s1",          ["--norm", "ln"]),
        ("gpt_dyt_a0.5_s1",    ["--norm", "dyt", "--alpha0", "0.5"]),
        ("gpt_dyt_a2_s1",      ["--norm", "dyt", "--alpha0", "2"]),
        ("gpt_dyt_a0.5_emb_s1", ["--norm", "dyt", "--alpha0", "0.5", "--emb_scale"]),
    ],
    # tiny ViT on CIFAR-10: LN reference and faithful DyT (alpha0 = 0.5 is the paper default for non-LLM models)
    "vit": [
        ("vit_ln_s1",  ["--norm", "ln"]),
        ("vit_dyt_s1", ["--norm", "dyt", "--alpha0", "0.5"]),
    ],
    # tiny CPU check, no GPU / no W&B
    "smoke": [
        ("smoke_ln",  ["--norm", "ln"]),
        ("smoke_dyt", ["--norm", "dyt", "--emb_scale"]),
    ],
}
SMOKE_ARGS = ["--n_layer", "2", "--n_head", "2", "--n_embd", "64", "--block_size", "32",
              "--batch_size", "16", "--max_iters", "40", "--eval_interval", "20",
              "--eval_iters", "5", "--warmup_iters", "5", "--precision", "fp32",
              "--data_dir", "/tmp/smoke_data", "--out_dir", "/tmp/smoke_out"]


def main():
    group = sys.argv[1] if len(sys.argv) > 1 else "baseline"
    smoke = group == "smoke"
    out_dir = "/tmp/smoke_out" if smoke else "out"
    if smoke:
        devices = ["cpu", "cpu"]
    else:
        import torch
        devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] or ["cpu"]
    os.makedirs("logs", exist_ok=True)
    q = queue.Queue()
    for job in GROUPS[group]:
        q.put(job)
    lock = threading.Lock()

    def say(msg):
        with lock:
            print(time.strftime("%H:%M:%S"), msg, flush=True)

    def worker(dev):
        while True:
            try:
                name, args = q.get_nowait()
            except queue.Empty:
                return
            if os.path.exists(os.path.join(out_dir, name, "result.json")):
                say(f"skip  {name} (already done)")
                continue
            script = "train_vit.py" if name.startswith("vit") else "train_gpt.py"
            cmd = [sys.executable, "-u", script, "--run_name", name, "--seed", "1",
                   "--device", dev, "--out_dir", out_dir] + args
            cmd += SMOKE_ARGS if smoke else ["--wandb", "--wandb_project", PROJECT]
            say(f"start {name} on {dev}")
            with open(f"logs/{name}.log", "w") as log:
                rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
            last = open(f"logs/{name}.log").read().strip().splitlines()[-1:] or [""]
            say(f"done  {name} (exit {rc}): {last[0]}")

    threads = [threading.Thread(target=worker, args=(d,)) for d in devices]
    [t.start() for t in threads]
    [t.join() for t in threads]
    say("ALL JOBS FINISHED")


if __name__ == "__main__":
    main()
