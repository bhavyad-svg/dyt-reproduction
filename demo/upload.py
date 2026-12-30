import os
import shutil

import wandb
from huggingface_hub import HfApi

api = HfApi(token=os.environ["HF_TOKEN"])
repo = api.whoami()["name"] + "/dyt-cifar10-demo"

os.makedirs("demo/weights", exist_ok=True)
for name in ("vit_ln", "vit_dyt", "vit_r7"):
    path = wandb.Api().artifact(f"dyt-repro-main/{name}_s1-files:latest").download(f"out/{name}")
    shutil.copy(f"{path}/final.pt", f"demo/weights/{name}.pt")
for f in ("vit.py", "dyt.py"):
    shutil.copy(f, "demo")

api.create_repo(repo, repo_type="space", space_sdk="gradio", exist_ok=True)
api.upload_folder(folder_path="demo", repo_id=repo, repo_type="space", ignore_patterns=["upload.py", "__pycache__/*"])
print(f"https://huggingface.co/spaces/{repo}")
