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
| setup | seeds | best val loss | final val loss | each seed (best) | ms/step |
|---|---|---|---|---|---|
| gpt_ln | 1,2,3 | 1.4637 ± 0.0040 | 1.697 ± 0.001 | 1.4631, 1.4680, 1.4600 | 122 |
| gpt_dyt_a0.5 | 1,2 | 1.7657 ± 0.0235 | 1.766 ± 0.024 | 1.7491, 1.7824 | 143 |
| gpt_dyt_a2 | 1,2 | 2.1064 ± 0.8299 | 2.110 ± 0.835 | 1.5196, 2.6933 | 133 |
| gpt_dyt_a0.5_emb | 1 | 1.4500 | 1.451 | 1.4500 | 138 |
| gpt_ln_emb | 1 | 1.4701 | 1.588 | 1.4701 | 127 |

| setup | seeds | final test acc | best test acc | each seed (final) | s/epoch |
|---|---|---|---|---|---|
| vit_ln | 1 | 83.47% | 83.58% | 83.47% | 15.1 |
| vit_dyt | 1 | 81.15% | 81.19% | 81.15% | 17.5 |

Mean ± standard deviation over seeds. The remaining seeds (2 and 3) are training now; this table is updated as they finish.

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

DyT with the default `alpha0 = 0.5` learns very slowly on the text model. `alpha0 = 2` is faster on seed 1 but got stuck near loss 2.7 on seed 2, and seed 3 was still at 3.35 at step 2290 when that run crashed. Adding the embedding scalar fixes the slow start and reaches the lowest best loss. LayerNorm reaches its best loss around step 1500 and then overfits; DyT with the embedding scalar keeps improving until the end.

## Next
- Removal ladder: take DyT apart one piece at a time (α, γ/β, the tanh itself, which layers get it, warm-up), 3 seeds each, on both models.
- Sweep of the starting α, a learning rate × precision sweep, and CIFAR-100 transfer.
