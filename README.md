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

## Results
Seeds 2 and 3 are still running. The table goes here once they are done.
