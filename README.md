# Does a Transformer Need Normalization?
Reproducing Dynamic Tanh (Zhu et al., CVPR 2025, arXiv 2503.10622) and stripping it down across tasks.
DSG Bring Your Own Project, reproducibility track.

DyT replaces every normalization layer with `DyT(x) = gamma * tanh(alpha * x) + beta`.

## Files
- `dyt.py`: DyT and every removal-ladder variant (`make_norm(kind, dim)`)
- `gpt.py`: nanoGPT-style model with a swappable norm
- `train_gpt.py`: Shakespeare-char training (fp16 + grad scaler, W&B logging)
- `test_dyt.py`: sanity tests (run first)

## Run
```
python test_dyt.py
python train_gpt.py --norm ln  --seed 1 --run_name gpt_ln_s1  --wandb
python train_gpt.py --norm dyt --seed 1 --run_name gpt_dyt_s1 --wandb
```
`--norm` takes: ln, dyt, r1, r1b, r2, r3, r3e, r3i, none. See the proposal's Table 1.

## Results
(to be filled in at mid-evaluation)
