# Does a Transformer Need Normalization?
Reproducing Dynamic Tanh (Zhu et al., CVPR 2025, arXiv 2503.10622) and stripping it down across tasks.
DSG Bring Your Own Project, reproducibility track.

DyT replaces every normalization layer with `DyT(x) = gamma * tanh(alpha * x) + beta`.

## Files
- `dyt.py`: DyT and every removal-ladder variant (`make_norm(kind, dim)`)
- `gpt.py`, `train_gpt.py`: nanoGPT-style text model on Shakespeare-char (10.65M parameters)
- `vit.py`, `train_vit.py`: small ViT on CIFAR-10 / CIFAR-100 (4.77M parameters), with fine-tuning via `--init_from`
- `run_queue.py`: runs groups of jobs over all GPUs and skips the ones already finished
- `analysis.py`: figures and result tables
- `test_dyt.py`: sanity tests (run first)

## Run
```
python test_dyt.py
python train_gpt.py --norm ln --seed 1 --run_name gpt_ln_s1 --wandb
python run_queue.py seeds --dry_run     # list the jobs in a group
python run_queue.py seeds ladder_gpt    # train them
python analysis.py fetch                # collect finished results from W&B
python analysis.py summary              # mean and std over seeds
```
Job groups: `seeds`, `ladder_gpt`, `ladder_vit`, `alpha0`, `lr_prec`, `transfer`.
`--norm` takes: ln, dyt, r1, r1b, r2, r3, r3e, r3i, none.

## Setup
| | Text model | Image model |
|---|---|---|
| Model | nanoGPT, 6 layers, 6 heads, width 384 (10.65M parameters) | ViT, patch 4, 6 layers, 8 heads, width 256 (4.77M parameters) |
| Data | Shakespeare-char, 90/10 split | CIFAR-10, random crop + flip |
| Training | 5000 steps, batch 64 × 256 characters, AdamW, lr 1e-3 → 1e-4 cosine, 100 warm-up steps, dropout 0.2 | 100 epochs, batch 128, AdamW, lr 1e-3 → 1e-5 cosine, 5 warm-up epochs |
| Both | fp16 with a gradient scaler, gradient clipping at 1.0, Kaggle T4 GPUs, one run per GPU | |

DyT starts at `alpha0 = 0.5` (the paper's default for non-LLM models) unless a run name says otherwise.
`emb` = a learnable scalar, starting at sqrt(384), that multiplies the input embedding (as in the paper's LLaMA setup).

## Results
Mean ± standard deviation over 3 seeds.

| Text model (Shakespeare-char) | best val loss | final val loss | each seed (best) | ms/step |
|---|---|---|---|---|
| LayerNorm | 1.4637 ± 0.0040 | 1.697 ± 0.001 | 1.4631, 1.4680, 1.4600 | 122 |
| LayerNorm + emb | 1.4616 ± 0.0114 | 1.585 ± 0.007 | 1.4701, 1.4659, 1.4487 | 128 |
| DyT, alpha0 = 0.5 | 2.0781 ± 0.5413 | 2.078 ± 0.541 | 1.7491, 1.7824, 2.7029 | 139 |
| DyT, alpha0 = 2 | 2.0163 ± 0.6072 | 2.019 ± 0.612 | 1.5196, 2.6933, 1.8361 | 136 |
| **DyT, alpha0 = 0.5 + emb** | **1.4495 ± 0.0064** | **1.452 ± 0.006** | 1.4500, 1.4429, 1.4556 | 143 |

| Image model (CIFAR-10 ViT) | final test acc | best test acc | each seed (final) | s/epoch |
|---|---|---|---|---|
| LayerNorm | 83.67% ± 0.66 | 83.78% ± 0.65 | 83.47, 84.41, 83.13 | 15.1 |
| DyT, alpha0 = 0.5 | 80.75% ± 0.51 | 80.87% ± 0.47 | 81.15, 80.92, 80.17 | 17.6 |

**Text model.** Plain DyT does not reproduce here: with either starting α it gets stuck on some seeds (loss 2.7 on one seed each), so its mean is far worse and very noisy.
With the learnable embedding scale, DyT matches LayerNorm. It is slightly lower (1.4495 vs 1.4637, below LayerNorm on all 3 seeds),
but LayerNorm with the same scale (1.4616 ± 0.0114) overlaps it, so the honest reading is "on par", not "better".
**Image model.** DyT is 2.9 points below LayerNorm, about 5 times the seed spread, so this gap is real for this small ViT;
the paper reports parity for much larger ViTs on ImageNet.
**Speed.** In plain PyTorch on a T4, DyT is 14–17% slower per step than LayerNorm, the opposite of the paper's reported speed-up (measured on much larger models and different hardware).

The text model reports the best validation loss over training, as nanoGPT does (its reference is 1.4697).
The image model reports test accuracy after the last epoch.

## Figures
**LayerNorm behaves like a tanh (the paper's main observation).** Input vs output of each LayerNorm in a trained LayerNorm model, before its affine part, with the best-fitting `c·tanh(αx)` in red.

![](figures/scurve_text.png)

In the text model the deeper layers and the final norm follow an S-shape and the first layer is close to linear, as in the paper.

![](figures/scurve_vit.png)

In the small ViT only the first layer bends. The deeper layers are close to linear, with a few extreme tokens far out on the left.

**Does the learned α track 1/std of the layer input?** The paper reports that it does.

![](figures/alpha_text_a2.png)
![](figures/alpha_text.png)
![](figures/alpha_vit.png)

Only loosely. With `alpha0 = 2`, α rises with 1/std (log-log correlation 0.79 over 13 layers) but over a much narrower range. With the embedding scalar there is no clear relation (correlation -0.26). In the ViT, two layers drive α to about 4e-4, which makes `tanh(αx) ≈ αx`: those layers have turned themselves linear, matching the nearly linear LayerNorm curves in the same blocks above.

**Training curves (seed 1)**

![](figures/curves_text.png)
![](figures/curves_vit.png)

DyT with the default `alpha0 = 0.5` learns very slowly on the text model. `alpha0 = 2` is faster on seed 1 but got stuck near loss 2.7 on seed 2 (seed 3 reached 1.84). Adding the embedding scalar fixes the slow start and reaches the lowest best loss. LayerNorm reaches its best loss around step 1500 and then overfits; DyT with the embedding scalar keeps improving until the end.

## Next
- Removal ladder: take DyT apart one piece at a time (α, γ/β, the tanh itself, which layers get it, warm-up), 3 seeds each, on both models.
- Sweep of the starting α, a learning rate × precision sweep, and CIFAR-100 transfer.
