import os
import sys

import torch
import torchvision
import wandb
from huggingface_hub import HfApi

sys.path.insert(0, ".")
from vit import ViT, ViTConfig

NAMES = ("vit_ln", "vit_dyt", "vit_r7")


def export(ckpt_path, out_path):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model = ViT(ViTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    model.eval()
    torch.onnx.export(model, torch.zeros(1, 3, 32, 32), out_path, input_names=["image"],
                      output_names=["logits"], opset_version=17, dynamo=False)


def save_samples(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    test = torchvision.datasets.CIFAR10("data", train=False, download=True)
    seen = set()
    for image, label in test:
        if label not in seen:
            image.save(os.path.join(out_dir, f"{label}.png"))
            seen.add(label)
        if len(seen) == 10:
            break


def main():
    api = HfApi(token=os.environ["HF_TOKEN"])
    repo = api.whoami()["name"] + "/dyt-cifar10-demo"
    os.makedirs("demo/weights", exist_ok=True)
    for name in NAMES:
        path = wandb.Api().artifact(f"dyt-repro-main/{name}_s1-files:latest").download(f"out/{name}")
        export(f"{path}/final.pt", f"demo/weights/{name}.onnx")
    save_samples("demo/samples")
    api.create_repo(repo, repo_type="space", space_sdk="static", exist_ok=True)
    api.upload_folder(folder_path="demo", repo_id=repo, repo_type="space",
                      allow_patterns=["index.html", "README.md", "weights/*.onnx", "samples/*.png"])
    print(f"https://huggingface.co/spaces/{repo}")


if __name__ == "__main__":
    main()
