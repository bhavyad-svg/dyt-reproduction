import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from dyt import LayerNorm


def load_model_and_batch(ckpt_path, data_dir, device):
    ck = torch.load(ckpt_path, map_location=device)
    if ck.get("kind") == "vit":
        from vit import ViT, ViTConfig
        from train_vit import load_cifar, normalize
        model = ViT(ViTConfig(**ck["config"])).to(device)
        _, (xte, _), _ = load_cifar(ck.get("dataset", "cifar10"), data_dir)
        batch = normalize(xte[:128].to(device), device)
    else:
        from gpt import GPT, GPTConfig
        from train_gpt import load_data
        cfg = GPTConfig(**ck["config"])
        model = GPT(cfg).to(device)
        _, val, _ = load_data(data_dir)
        val = torch.from_numpy(val).to(device)
        ix = torch.randint(len(val) - cfg.block_size - 1, (32,), device=device)
        batch = torch.stack([val[i:i + cfg.block_size] for i in ix])
    model.load_state_dict(ck["model"])
    return model.eval(), batch


@torch.no_grad()
def record_layernorm_io(model, batch):
    rec, hooks = [], []
    for name, m in model.named_modules():
        if isinstance(m, LayerNorm):
            def hook(mod, inp, out, n=name):
                x = inp[0].float()
                y = torch.nn.functional.layer_norm(x, mod.weight.shape, None, None, mod.eps)
                rec.append((n, x.flatten().cpu().numpy(), y.flatten().cpu().numpy()))
            hooks.append(m.register_forward_hook(hook))
    model(batch)
    for h in hooks:
        h.remove()
    return rec


def fit_tanh(x, y):
    best = (None, None, np.inf)
    for alpha in np.logspace(-3, 1.5, 120):
        t = np.tanh(alpha * x)
        c = (t @ y) / max(t @ t, 1e-12)
        err = np.mean((c * t - y) ** 2)
        if err < best[2]:
            best = (alpha, c, err)
    return best


def cmd_scurve(a):
    plot_scurve(a.ckpt, a.data_dir, a.out)


def plot_scurve(ckpt, data_dir, out):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, batch = load_model_and_batch(ckpt, data_dir, device)
    rec = record_layernorm_io(model, batch)
    n = len(rec)
    pick = sorted(set(np.linspace(0, n - 1, min(8, n)).round().astype(int)))
    rng = np.random.default_rng(0)
    cols = 4
    rows = int(np.ceil(len(pick) / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(4 * cols, 3.6 * rows), squeeze=False)
    for ax, k in zip(axs.flat, pick):
        name, x, y = rec[k]
        s = rng.choice(len(x), size=min(20000, len(x)), replace=False)
        xs, ys = x[s], y[s]
        ax.scatter(xs, ys, s=1, alpha=0.25, color="tab:blue", rasterized=True)
        alpha, c, err = fit_tanh(xs, ys)
        g = np.linspace(xs.min(), xs.max(), 400)
        ax.plot(g, c * np.tanh(alpha * g), color="crimson", lw=1.5, label=f"c·tanh(αx), α={alpha:.2f}")
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("LayerNorm input x")
        ax.set_ylabel("output (before γ, β)")
        ax.legend(fontsize=7, loc="upper left")
    for ax in list(axs.flat)[len(pick):]:
        ax.axis("off")
    fig.suptitle(f"LayerNorm input vs output in a trained model ({os.path.basename(os.path.dirname(ckpt))})")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)


def cmd_alpha(a):
    print(plot_alpha(json.load(open(a.result)), a.out))


def plot_alpha(res, out):
    hist = [h for h in res["history"] if any(k.startswith("alpha/") and h[k] is not None for k in h)]
    xkey = "iter" if "iter" in hist[0] else "epoch"
    names = sorted(k[len("alpha/"):] for k in hist[-1] if k.startswith("alpha/"))
    if not names:
        raise SystemExit("no alpha/* entries in this result (is it a DyT run?)")
    xs = [h[xkey] for h in hist]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    al = np.abs([hist[-1][f"alpha/{n}"] for n in names])
    inv = np.array([hist[-1][f"inv_std/{n}"] for n in names])
    ax1.scatter(inv, al, color="tab:blue")
    lim = [min(inv.min(), al.min()) * 0.8, max(inv.max(), al.max()) * 1.2]
    ax1.plot(lim, lim, "k--", lw=1, label="α = 1/std")
    ax1.set_xscale("log"); ax1.set_yscale("log")
    ax1.set_xlabel("1 / std of the layer's input"); ax1.set_ylabel("learned α")
    ax1.set_title("end of training, one point per DyT layer"); ax1.legend()
    for n in names:
        ax2.plot(xs, [h[f"alpha/{n}"] for h in hist], lw=1, label=n)
    ax2.set_xlabel(xkey); ax2.set_ylabel("α"); ax2.set_title("α during training")
    ax2.legend(fontsize=5, ncol=2)
    fig.suptitle(res["run"])
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    corr = np.corrcoef(np.log(inv), np.log(al))[0, 1] if len(names) > 2 else float("nan")
    print(f"saved {out}; log-log correlation of |α| with 1/std over {len(names)} layers: {corr:.3f}; "
          f"|α| range {al.min():.4f} to {al.max():.3f}")
    return corr


def plot_curves(runs, out, title):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for label, hist in runs.items():
        rows = [h for h in hist if h.get("val_loss") is not None or h.get("test_acc") is not None]
        if not rows:
            continue
        xk, yk = ("iter", "val_loss") if rows[0].get("val_loss") is not None else ("epoch", "test_acc")
        rows.sort(key=lambda h: h[xk])
        ax.plot([h[xk] for h in rows], [h[yk] for h in rows], lw=1.4, label=label)
    ax.set_xlabel(xk); ax.set_ylabel(yk.replace("_", " ")); ax.set_title(title)
    if yk == "val_loss":
        ax.set_ylim(1.3, 3.0)
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
    print("saved", out)


def cmd_table(a):
    rows = []
    for f in sorted(glob.glob(os.path.join(a.out_dir, "*", "result.json"))):
        r = json.load(open(f))
        ar = r["args"]
        is_vit = "final_acc" in r
        metric = f"{100 * r['final_acc']:.2f}% acc" if is_vit and r["final_acc"] is not None else (
            f"{r['best_val']:.4f} val" if not is_vit else "n/a")
        speed = f"{r['s_per_epoch']:.1f} s/epoch" if is_vit else f"{r['ms_per_step']:.0f} ms/step"
        rows.append((r["run"], ar["norm"], ar["alpha0"], ar["seed"], metric,
                     "yes" if r["diverged"] else "no", f"{r['train_time_s']/60:.1f}", speed))
    print("| run | norm | α0 | seed | result | diverged | min | speed |")
    print("|---|---|---|---|---|---|---|---|")
    for row in rows:
        print("| " + " | ".join(str(c) for c in row) + " |")


def cmd_fetch(a):
    import wandb
    api = wandb.Api()
    for r in api.runs(a.project):
        if r.state != "finished":
            continue
        dst = os.path.join(a.out_dir, r.name)
        if os.path.exists(os.path.join(dst, "result.json")):
            continue
        arts = [x for x in r.logged_artifacts() if x.type == "model"]
        if not arts:
            print("no files stored for", r.name, dict(r.summary).get("best_val", dict(r.summary).get("final_acc")))
            continue
        for f in arts[-1].files():
            if f.name == "result.json" or r.name in a.ckpt:
                f.download(dst, exist_ok=True)
        print("fetched", r.name)


def cmd_figures(a):
    import wandb
    api = wandb.Api()
    os.makedirs(a.fig_dir, exist_ok=True)
    runs = {r.name: r for r in api.runs(a.project) if r.state == "finished"}
    print("finished runs:", sorted(runs))
    hist = lambda n: [dict(h) for h in runs[n].scan_history()] if n in runs else []
    made = {}

    def attempt(name, fn):
        try:
            fn()
            made[name] = os.path.join(a.fig_dir, name + ".png")
        except Exception as e:
            print(f"{name}: skipped ({type(e).__name__}: {e})")

    def ckpt(run, fname):
        d = api.artifact(f"{a.project}/{run}-files:latest").download(os.path.join(a.fig_dir, "_ckpt", run))
        path = os.path.join(d, fname)
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        os.makedirs(os.path.join(a.fig_dir, "_ckpt", run), exist_ok=True)
        return path

    def scurve(name, cands, fname):
        for run in cands:
            try:
                p = ckpt(run, fname)
            except Exception as e:
                print(f"{name}: no {fname} for {run} ({type(e).__name__})")
                continue
            plot_scurve(p, a.data_dir, os.path.join(a.fig_dir, name + ".png"))
            print(f"{name}: from {run}")
            return
        raise RuntimeError("no checkpoint found")

    attempt("scurve_text", lambda: scurve("scurve_text", ["gpt_ln_s2", "gpt_ln_s3", "gpt_ln_s1"], "best.pt"))
    attempt("scurve_vit", lambda: scurve("scurve_vit", ["vit_ln_s1", "vit_ln_s2", "vit_ln_s3"], "final.pt"))
    for name, run in [("alpha_text", "gpt_dyt_a0.5_emb_s1"), ("alpha_text_a2", "gpt_dyt_a2_s1"),
                      ("alpha_vit", "vit_dyt_s1")]:
        attempt(name, lambda run=run, name=name: plot_alpha(
            {"run": run, "history": hist(run)}, os.path.join(a.fig_dir, name + ".png")))
    text = {lab: hist(n) for lab, n in [("LayerNorm (s1)", "gpt_ln_s1"), ("DyT α0=0.5 (s1)", "gpt_dyt_a0.5_s1"),
                                        ("DyT α0=2 (s1)", "gpt_dyt_a2_s1"), ("DyT α0=2 (s2)", "gpt_dyt_a2_s2"),
                                        ("DyT α0=0.5 + emb. scale (s1)", "gpt_dyt_a0.5_emb_s1")] if n in runs}
    attempt("curves_text", lambda: plot_curves(text, os.path.join(a.fig_dir, "curves_text.png"),
                                               "Shakespeare-char, validation loss"))
    vit = {lab: hist(n) for lab, n in [("LayerNorm (s1)", "vit_ln_s1"), ("DyT α0=0.5 (s1)", "vit_dyt_s1")] if n in runs}
    attempt("curves_vit", lambda: plot_curves(vit, os.path.join(a.fig_dir, "curves_vit.png"),
                                              "CIFAR-10, test accuracy"))
    if made:
        wandb.init(project=a.project, name="figures", job_type="analysis")
        wandb.log({k: wandb.Image(v) for k, v in made.items()})
        wandb.finish()
    print("FIGURES MADE:", sorted(made))


LADDER = [
    ("ln", "LayerNorm"), ("dyt", "DyT"),
    ("r1", "R1  no α (tanh x)"), ("r1b", "R1b α frozen"), ("r2", "R2  no γ, β"),
    ("r3", "R3  hardtanh"), ("r3e", "R3e erf + shift (Derf)"), ("r3i", "R3i no squash (αx)"),
    ("r4", "R4  no final norm"), ("r5a", "R5a DyT before attention only"),
    ("r5b", "R5b DyT before MLP only"), ("r6", "R6  no warm-up"), ("r7", "R7  no normalization"),
]


def seeds_of(summ, base):
    out = []
    for name, s in summ.items():
        if name.startswith(base + "_s") and name[len(base) + 2:].isdigit():
            out.append((int(name[len(base) + 2:]), s))
    return sorted(out, key=lambda t: t[0])


def metric(s, vit):
    if s.get("diverged"):
        return None
    v = s.get("final_acc") if vit else s.get("best_val")
    return None if v is None else (100 * v if vit else v)


def ladder_rows(summ, vit):
    p = "vit" if vit else "gpt"
    base = {"ln": f"{p}_ln", "dyt": f"{p}_dyt" if vit else "gpt_dyt_a0.5_emb"}
    rows = []
    for suf, label in LADDER:
        runs = seeds_of(summ, base.get(suf, f"{p}_{suf}"))
        vals = [metric(s, vit) for _, s in runs]
        nd = sum(bool(s.get("diverged")) for _, s in runs)
        rows.append((label, [v for v in vals if v is not None], nd, len(runs)))
    return rows


def plot_ladder(rows, vit, out):
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(rows) + 1.2))
    ys = np.arange(len(rows))[::-1]
    ok = [np.mean(v) for _, v, _, _ in rows if v]
    if not ok:
        raise RuntimeError("no finished ladder runs yet")
    lo, hi = min(min(v) for _, v, _, _ in rows if v), max(max(v) for _, v, _, _ in rows if v)
    pad = 0.08 * (hi - lo + 1e-9)
    for y, (label, v, nd, n) in zip(ys, rows):
        color = "tab:gray" if label in ("LayerNorm", "DyT") else "tab:blue"
        if v:
            ax.errorbar(np.mean(v), y, xerr=np.std(v, ddof=1) if len(v) > 1 else 0, fmt="o", color=color, capsize=3)
            ax.scatter(v, [y] * len(v), s=10, color=color, alpha=0.5, zorder=3)
        note = (f"diverged {nd}/{n}" if nd else "") if n else "not run yet"
        if note:
            ax.text(hi + pad, y, note, va="center", fontsize=8, color="crimson")
    ref = {label: np.mean(v) for label, v, _, _ in rows if label in ("LayerNorm", "DyT") and v}
    for label, ls in (("LayerNorm", ":"), ("DyT", "--")):
        if label in ref:
            ax.axvline(ref[label], color="gray", ls=ls, lw=1)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9)
    ax.set_xlim(lo - pad, hi + 6 * pad)
    ax.set_xlabel("final test accuracy (%) — higher is better" if vit else "best validation loss — lower is better")
    ax.set_title(("CIFAR-10 ViT" if vit else "Shakespeare-char") + ": removal ladder (mean ± std over seeds)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
    print("saved", out)


def ladder_table(rows, vit):
    unit = "final test acc (%)" if vit else "best val loss"
    L = [f"| variant | seeds | {unit} | each seed | diverged |", "|---|---|---|---|---|"]
    for label, v, nd, n in rows:
        if not n:
            continue
        f = (lambda x: f"{x:.2f}") if vit else (lambda x: f"{x:.4f}")
        m = "-" if not v else f(np.mean(v)) + (f" ± {f(np.std(v, ddof=1))}" if len(v) > 1 else "")
        L.append(f"| {label.replace('  ', ' ')} | {n} | {m} | {', '.join(map(f, v))} | {nd}/{n} |")
    return "\n".join(L)


def plot_alpha0(summ, out):
    xs, ys, ds = [], [], []
    for a0 in ("0.1", "0.5", "1", "2", "4"):
        v = [metric(s, False) for _, s in seeds_of(summ, f"gpt_dyt_a{a0}_emb")]
        if v:
            good = [x for x in v if x is not None]
            xs.append(float(a0)); ys.append(np.mean(good) if good else np.nan); ds.append(len(v) - len(good))
    if not xs:
        raise RuntimeError("no alpha0 sweep runs yet")
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.plot(xs, ys, "o-", label="DyT + embedding scale")
    for x, y, d in zip(xs, ys, ds):
        if d:
            ax.annotate(f"{d} diverged", (x, y), fontsize=8, color="crimson")
    ln = [metric(s, False) for _, s in seeds_of(summ, "gpt_ln")]
    if ln:
        ax.axhline(np.mean(ln), color="gray", ls=":", label="LayerNorm")
    ax.set_xscale("log"); ax.set_xlabel("starting α (alpha0)"); ax.set_ylabel("best validation loss")
    ax.set_title("Shakespeare-char: effect of the starting α"); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
    print("saved", out)


def lr_prec_table(summ):
    L = ["| norm | precision | lr 3e-4 | lr 1e-3 | lr 3e-3 |", "|---|---|---|---|---|"]
    any_ = False
    for n, base in (("LayerNorm", "gpt_ln"), ("DyT", "gpt_dyt")):
        for p in ("fp16", "fp32"):
            cells = []
            for lr in ("3e-4", "1e-3", "3e-3"):
                if lr == "1e-3" and p == "fp16":
                    runs = seeds_of(summ, "gpt_ln" if n == "LayerNorm" else "gpt_dyt_a0.5_emb")[:1]
                else:
                    runs = seeds_of(summ, f"{base}_lr{lr}_{p}")
                if not runs:
                    cells.append("-"); continue
                any_ = True
                v = metric(runs[0][1], False)
                cells.append("diverged" if v is None else f"{v:.4f}")
            L.append(f"| {n} | {p} | " + " | ".join(cells) + " |")
    return "\n".join(L) if any_ else ""


def transfer_table(summ):
    L = ["| norm | start | CIFAR-100 final acc (%) | each seed |", "|---|---|---|---|"]
    any_ = False
    for n in ("ln", "dyt"):
        for how, lab in (("ft", "from CIFAR-10 model"), ("scratch", "from scratch")):
            v = [metric(s, True) for _, s in seeds_of(summ, f"c100_{n}_{how}")]
            v = [x for x in v if x is not None]
            if not v:
                continue
            any_ = True
            m = f"{np.mean(v):.2f}" + (f" ± {np.std(v, ddof=1):.2f}" if len(v) > 1 else "")
            L.append(f"| {'LayerNorm' if n == 'ln' else 'DyT'} | {lab} | {m} | {', '.join(f'{x:.2f}' for x in v)} |")
    return "\n".join(L) if any_ else ""


def make_results(summ, fig_dir):
    os.makedirs(fig_dir, exist_ok=True)
    made, md = {}, []
    for vit, name in ((False, "ladder_text"), (True, "ladder_vit")):
        rows = ladder_rows(summ, vit)
        try:
            plot_ladder(rows, vit, os.path.join(fig_dir, name + ".png"))
            made[name] = os.path.join(fig_dir, name + ".png")
            md += [f"### Removal ladder, {'CIFAR-10 ViT' if vit else 'Shakespeare-char'}", ladder_table(rows, vit), ""]
        except Exception as e:
            print(f"{name}: skipped ({e})")
    try:
        plot_alpha0(summ, os.path.join(fig_dir, "alpha0_sweep.png"))
        made["alpha0_sweep"] = os.path.join(fig_dir, "alpha0_sweep.png")
    except Exception as e:
        print(f"alpha0_sweep: skipped ({e})")
    for title, t in (("Learning rate × precision (text model, seed 1)", lr_prec_table(summ)),
                     ("CIFAR-100 transfer (30 epochs)", transfer_table(summ))):
        if t:
            md += [f"### {title}", t, ""]
    return made, "\n".join(md)


def cmd_results(a):
    import wandb
    api = wandb.Api()
    summ = {}
    for r in api.runs(a.project):
        if r.state == "finished":
            summ[r.name] = {k: r.summary.get(k) for k in ("best_val", "final_acc", "best_acc", "diverged")}
    made, md = make_results(summ, a.fig_dir)
    with open(os.path.join(a.fig_dir, "results.md"), "w") as f:
        f.write(md)
    print(md)
    if made:
        wandb.init(project=a.project, name="results", job_type="analysis")
        wandb.log({k: wandb.Image(v) for k, v in made.items()})
        wandb.save(os.path.join(a.fig_dir, "results.md"), base_path=a.fig_dir, policy="now")
        wandb.finish()
    print("RESULTS MADE:", sorted(made))


CONVERGENCE = [
    (False, [1.60, 1.50], [("gpt_ln", "LayerNorm"), ("gpt_ln_emb", "LayerNorm + emb"),
        ("gpt_dyt_a0.5_emb", "DyT + emb"), ("gpt_dyt_a0.5", "DyT, alpha0 = 0.5, no emb"),
        ("gpt_dyt_a2", "DyT, alpha0 = 2, no emb"), ("gpt_r1", "R1 tanh(x)"), ("gpt_r3i", "R3i no squash"),
        ("gpt_r6", "R6 no warm-up"), ("gpt_r7", "R7 no normalization")]),
    (True, [75.0, 80.0], [("vit_ln", "LayerNorm"), ("vit_dyt", "DyT"), ("vit_r1", "R1 tanh(x)"),
        ("vit_r3i", "R3i no squash"), ("vit_r5b", "R5b DyT in MLP only"), ("vit_r6", "R6 no warm-up"),
        ("vit_r7", "R7 no normalization")]),
]


def first_crossing(curve, target, lower):
    for i, (x, y) in enumerate(curve):
        if (y <= target) if lower else (y >= target):
            if i == 0:
                return x
            a, b = curve[i - 1]
            return a + (x - a) * (target - b) / (y - b)
    return None


def convergence_table(runs, vit, targets, groups):
    unit, col = ("acc", "epochs") if vit else ("loss", "steps")
    head = "".join(f" {col} to {unit} {t:g}{'%' if vit else ''} | minutes |" for t in targets)
    L = [f"| Model |{head}", "|---|" + "---|" * (2 * len(targets))]
    for base, label in groups:
        found = [v for _, v in seeds_of(runs, base)]
        if not found:
            continue
        speed = np.mean([spd for _, spd in found])
        cells = []
        for t in targets:
            hit = [x for x in (first_crossing(c, t, not vit) for c, _ in found) if x is not None]
            if not hit:
                cells += ["never", "-"]
                continue
            note = "" if len(hit) == len(found) else f" ({len(hit)}/{len(found)} seeds)"
            mins = np.mean(hit) * speed / (60 if vit else 60000)
            cells += [f"{np.mean(hit):.0f}{note}", f"{mins:.1f}"]
        L.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(L)


def plot_convergence(curves, out):
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.6))
    for row, (vit, name) in enumerate(((False, "Shakespeare-char"), (True, "CIFAR-10 ViT"))):
        for label, (x, y, speed) in curves[vit].items():
            axs[row][0].plot(x, y, lw=1.5, label=label)
            axs[row][1].plot(np.array(x) * speed / (60 if vit else 60000), y, lw=1.5, label=label)
        for col, xlabel in enumerate(("epoch" if vit else "training step", "training minutes")):
            ax = axs[row][col]
            ax.set_xlabel(xlabel)
            ax.set_ylabel("test accuracy (%)" if vit else "validation loss")
            ax.set_title(f"{name}, mean of 3 seeds", fontsize=10)
            ax.set_ylim((55, 86) if vit else (1.4, 2.2))
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)


def cmd_convergence(a):
    import wandb
    api = wandb.Api()
    runs = {}
    for r in api.runs(a.project):
        if r.state != "finished" or not r.name.startswith(("gpt_", "vit_")):
            continue
        vit = r.name.startswith("vit_")
        xk, yk = ("epoch", "test_acc") if vit else ("iter", "val_loss")
        curve = [(h.get(xk, h.get("_step")), (100 if vit else 1) * h[yk])
                 for h in r.scan_history() if isinstance(h.get(yk), float)]
        runs[r.name] = (curve, r.summary.get("s_per_epoch" if vit else "ms_per_step"))
    os.makedirs(a.fig_dir, exist_ok=True)
    md, curves = [], {}
    for vit, targets, groups in CONVERGENCE:
        md += [f"### {'CIFAR-10 ViT' if vit else 'Shakespeare-char'}",
               convergence_table(runs, vit, targets, groups), ""]
        curves[vit] = {}
        for base, label in ((groups[0]), (groups[1] if vit else groups[2]), (groups[-1])):
            found = [v for _, v in seeds_of(runs, base)]
            if found:
                x = [p[0] for p in found[0][0]]
                y = np.mean([[p[1] for p in c] for c, _ in found], axis=0)
                curves[vit][label] = (x, y, np.mean([s for _, s in found]))
    print("\n".join(md))
    plot_convergence(curves, os.path.join(a.fig_dir, "convergence.png"))


def cmd_summary(a):
    groups = {}
    for f in sorted(glob.glob(os.path.join(a.out_dir, "*", "result.json"))):
        r = json.load(open(f))
        name, seed = r["run"].rsplit("_s", 1)
        groups.setdefault(name, []).append((int(seed), r))
    print("| setup | seeds | result (mean ± std) | each seed | diverged |")
    print("|---|---|---|---|---|")
    for name, rs in groups.items():
        rs.sort(key=lambda t: t[0])
        vit = "final_acc" in rs[0][1]
        fmt = (lambda v: f"{100 * v:.2f}%") if vit else (lambda v: f"{v:.4f}")
        ok = [r["final_acc"] if vit else r["best_val"] for _, r in rs if not r["diverged"]]
        nd = sum(r["diverged"] for _, r in rs)
        res = "-" if not ok else fmt(np.mean(ok)) + (f" ± {fmt(np.std(ok, ddof=1))}" if len(ok) > 1 else "")
        print(f"| {name} | {','.join(str(s) for s, _ in rs)} | {res} | {', '.join(map(fmt, ok))} | {nd}/{len(rs)} |")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scurve"); s.add_argument("--ckpt", required=True)
    s.add_argument("--out", default="scurve.png"); s.add_argument("--data_dir", default="data")
    s.set_defaults(f=cmd_scurve)
    s = sub.add_parser("alpha"); s.add_argument("--result", required=True)
    s.add_argument("--out", default="alpha.png"); s.set_defaults(f=cmd_alpha)
    s = sub.add_parser("table"); s.add_argument("--out_dir", default="out"); s.set_defaults(f=cmd_table)
    s = sub.add_parser("fetch"); s.add_argument("--out_dir", default="out")
    s.add_argument("--project", default="dyt-repro-main")
    s.add_argument("--ckpt", nargs="*", default=[], help="runs whose model file to download too")
    s.set_defaults(f=cmd_fetch)
    s = sub.add_parser("figures"); s.add_argument("--project", default="dyt-repro-main")
    s.add_argument("--fig_dir", default="figures"); s.add_argument("--data_dir", default="data")
    s.set_defaults(f=cmd_figures)
    s = sub.add_parser("results"); s.add_argument("--project", default="dyt-repro-main")
    s.add_argument("--fig_dir", default="figures"); s.set_defaults(f=cmd_results)
    s = sub.add_parser("convergence"); s.add_argument("--project", default="dyt-repro-main")
    s.add_argument("--fig_dir", default="figures"); s.set_defaults(f=cmd_convergence)
    s = sub.add_parser("summary"); s.add_argument("--out_dir", default="out"); s.set_defaults(f=cmd_summary)
    a = p.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
