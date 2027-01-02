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

## Removal ladder

Each row changes one thing relative to DyT. Text: α0 = 0.5 with the embedding scale. Image: α0 = 0.5. Mean ± std over 3 seeds.

### Text model (best val loss)

| Version | Loss |
|---|---|
| LayerNorm | 1.4637 ± 0.0040 |
| DyT | 1.4495 ± 0.0064 |
| R1: tanh(x), no α | 1.4282 ± 0.0018 |
| R1b: α frozen | 1.4474 ± 0.0007 |
| R2: no γ, β | 1.4417 ± 0.0116 |
| R3: hardtanh | 1.4514 ± 0.0033 |
| R3e: erf | 1.4491 ± 0.0035 |
| R3i: no squash | 1.4845 ± 0.0044 |
| R4: no final norm | 1.4853 ± 0.0063 |
| R5a: DyT in attention only | 1.4544 ± 0.0050 |
| R5b: DyT in MLP only | 1.4411 ± 0.0015 |
| R6: no warm-up | 1.4709 ± 0.0139 |
| R7: no normalization | 1.4739 ± 0.0024 |

![Text ladder](figures/ladder_text.png)

### Image model (final CIFAR-10 test accuracy)

| Version | Accuracy |
|---|---|
| LayerNorm | 83.67% ± 0.66 |
| DyT | 80.75% ± 0.51 |
| R1: tanh(x), no α | 79.01% ± 0.99 |
| R1b: α frozen | 80.74% ± 0.19 |
| R2: no γ, β | 81.10% ± 0.27 |
| R3: hardtanh | 80.96% ± 0.22 |
| R3e: erf | 80.73% ± 0.15 |
| R3i: no squash | 80.76% ± 0.33 |
| R4: no final norm | 81.96% ± 0.60 |
| R5a: DyT in attention only | 83.09% ± 0.13 |
| R5b: DyT in MLP only | 76.04% ± 1.17 |
| R6: no warm-up | 81.36% ± 0.24 |
| R7: no normalization | 84.02% ± 0.23 |

![ViT ladder](figures/ladder_vit.png)

### Reading

- Text: the squash and the final norm matter (removing either costs about 0.035 in loss). The squash shape, a learned α and γ/β matter little. Fixed α = 1 (R1) is the best version.
- Image: the order is different. Removing the squash changes nothing, R1 is below full DyT, and DyT only in the MLP (R5b) is clearly worst.
- Image: no normalization at all (R7) scores as high as LayerNorm, within the seed spread. So this small ViT does not need normalization on CIFAR-10, and DyT is below having none.

## Starting α sweep (text, with embedding scale, 1 seed except 0.5)

| α0 | 0.1 | 0.5 (3 seeds) | 1 | 2 | 4 |
|---|---|---|---|---|---|
| best val loss | 1.4939 | 1.4495 | 1.4260 | 1.4328 | 1.6904 |

## Learning rate × precision (text, best val loss, 1 seed)

| Model | lr 3e-4 fp16 / fp32 | lr 1e-3 fp16 / fp32 | lr 3e-3 fp16 / fp32 |
|---|---|---|---|
| LayerNorm | 1.4780 / 1.4814 | 1.4637* / 1.4695 | 1.4704 / 1.4716 |
| DyT + emb | 1.5644 / 1.5693 | 1.4495* / 1.4528 | 1.4607 / 1.4546 |

\* 3-seed mean. fp16 and fp32 differ by less than 0.01 in every pair. Both models do best at the default lr 1e-3, so the comparison above is not helped by tuning either one. At lr 3e-4 DyT falls much further behind (1.56 vs 1.48).

## CIFAR-100 transfer (test accuracy, 3 seeds)

30 epochs, lr 3e-4.

| Model | Fine-tuned from CIFAR-10 | From scratch |
|---|---|---|
| LayerNorm | 57.04 ± 1.03 | 55.02 ± 0.68 |
| DyT | 56.22 ± 0.24 | 39.78 ± 0.31 |

## Corrupted images (CIFAR-10-C)

The same trained ViTs, tested on 19 kinds of corruption at 5 severity levels. Mean ± std over 3 seeds.

| Model | Clean accuracy | CIFAR-10-C accuracy | Drop |
|---|---|---|---|
| LayerNorm | 83.67 | 69.05 ± 0.80 | 14.62 |
| DyT | 80.75 | 67.11 ± 0.18 | 13.64 |
| No normalization | 84.02 | 66.88 ± 0.39 | 17.14 |

LayerNorm is the most accurate on corrupted images. The model with no normalization is level with LayerNorm on clean images but loses the most under corruption and ends up level with DyT.

Run with `python eval_cifar_c.py --data CIFAR-10-C vit_ln_s1 vit_dyt_s1`.

## Convergence

Training needed to first reach a fixed target, mean of 3 seeds. Text targets are validation loss (checked every 250 steps, interpolated); image targets are test accuracy. Minutes are steps or epochs multiplied by the measured time per step on a T4.

| Text model | steps to loss 1.6 | minutes | steps to loss 1.5 | minutes |
|---|---|---|---|---|
| LayerNorm | 710 | 1.4 | 1117 | 2.3 |
| LayerNorm + emb | 764 | 1.6 | 1210 | 2.6 |
| DyT + emb | 1450 | 3.5 | 2401 | 5.7 |
| R7: no normalization | 761 | 1.5 | 1380 | 2.8 |

| Image model | epochs to 75% | minutes | epochs to 80% | minutes |
|---|---|---|---|---|
| LayerNorm | 20 | 5.0 | 33 | 8.2 |
| DyT | 21 | 6.2 | 72 | 21.1 |
| R7: no normalization | 24 | 5.1 | 40 | 8.7 |

![Convergence](figures/convergence.png)

- Text: DyT needs about twice as many steps as LayerNorm and 2.5 times the time, but ends at a lower best loss because LayerNorm overfits after about step 1500.
- Image: DyT keeps pace up to 75% and then slows down, needing about twice the epochs to reach 80%.
- Without the embedding scale, DyT reached loss 1.5 on none of the 3 seeds with α0 = 0.5 or α0 = 2.
- All runs use the same fixed learning-rate schedule, so these step counts hold for that schedule only.

Run with `python analysis.py convergence`.

## What did not work

- Plain DyT on text got stuck (loss about 2.7) on one seed each with α0 = 0.5 and α0 = 2. The embedding scale was added to the text ladder for this reason.
- Two early runs crashed (gpt_dyt_a2_s3, and one duplicate of gpt_dyt_a0.5_emb_s1).
- DyT was 14-17% slower per step, not faster as the paper reports.
