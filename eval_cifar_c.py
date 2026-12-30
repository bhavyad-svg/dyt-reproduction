import argparse
import glob
import json
import os

import numpy as np
import torch

from train_vit import normalize
from vit import ViT, ViTConfig


def load_run(run, out_dir, project, device):
    path = os.path.join(out_dir, run, "final.pt")
    if not os.path.exists(path):
        import wandb
        art = wandb.Api().artifact(f"{project}/{run}-files:latest")
        path = os.path.join(art.download(os.path.join(out_dir, run)), "final.pt")
    ckpt = torch.load(path, map_location="cpu")
    model = ViT(ViTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


@torch.no_grad()
def accuracy(model, images, labels, device):
    correct = 0
    for k in range(0, len(images), 500):
        x = torch.from_numpy(images[k:k + 500].copy()).permute(0, 3, 1, 2).to(device)
        y = torch.from_numpy(labels[k:k + 500].copy()).to(device)
        correct += (model(normalize(x, device)).argmax(1) == y).sum().item()
    return 100 * correct / len(images)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--data", default="CIFAR-10-C")
    p.add_argument("--out_dir", default="out")
    p.add_argument("--project", default="dyt-repro-main")
    p.add_argument("--result", default="cifar_c.json")
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    labels = np.load(os.path.join(a.data, "labels.npy")).astype(np.int64)
    files = sorted(f for f in glob.glob(os.path.join(a.data, "*.npy")) if not f.endswith("labels.npy"))
    if not files:
        raise SystemExit(f"no corruption files in {a.data}")

    results = {}
    for run in a.runs:
        model = load_run(run, a.out_dir, a.project, device)
        results[run] = {}
        for f in files:
            name = os.path.splitext(os.path.basename(f))[0]
            images = np.load(f, mmap_mode="r")
            results[run][name] = [accuracy(model, images[s:s + 10000], labels[s:s + 10000], device)
                                  for s in range(0, len(images), 10000)]
        mean = np.mean(list(results[run].values()))
        print(f"{run}: mean accuracy over {len(files)} corruptions = {mean:.2f}%", flush=True)
        with open(a.result, "w") as out:
            json.dump(results, out, indent=1)


if __name__ == "__main__":
    main()
