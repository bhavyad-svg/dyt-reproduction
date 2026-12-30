import gradio as gr
import numpy as np
import torch
from PIL import Image

from vit import ViT, ViTConfig

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(3, 1, 1)
MODELS = {"LayerNorm": "vit_ln", "DyT": "vit_dyt", "No normalization": "vit_r7"}


def load(name):
    ckpt = torch.load(f"weights/{name}.pt", map_location="cpu")
    model = ViT(ViTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    return model.eval()


models = {label: load(name) for label, name in MODELS.items()}


@torch.no_grad()
def predict(image):
    if image is None:
        return [None] * len(models)
    image = image.convert("RGB")
    side = min(image.size)
    left, top = (image.width - side) // 2, (image.height - side) // 2
    image = image.crop((left, top, left + side, top + side)).resize((32, 32), Image.BILINEAR)
    x = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0
    x = ((x - MEAN) / STD).unsqueeze(0)
    return [dict(zip(CLASSES, m(x).softmax(1)[0].tolist())) for m in models.values()]


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Image"),
    outputs=[gr.Label(num_top_classes=3, label=label) for label in models],
    title="Does a Transformer need normalization?",
    description="Small ViTs trained on CIFAR-10. They only know these 10 classes: " + ", ".join(CLASSES) + ".",
)

if __name__ == "__main__":
    demo.launch()
