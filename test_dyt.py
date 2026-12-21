"""Sanity tests: run `python test_dyt.py` before any training."""
import torch
from dyt import DyT, make_norm, ALL_KINDS
from gpt import GPT, GPTConfig

torch.manual_seed(0)

# 1. DyT matches the official formula gamma*tanh(alpha*x)+beta on random inputs
d = DyT(16, alpha0=0.5)
d.weight.data = torch.randn(16); d.bias.data = torch.randn(16)
x = torch.randn(4, 8, 16) * 3
ref = d.weight * torch.tanh(0.5 * x) + d.bias
assert torch.allclose(d(x), ref, atol=1e-6), "DyT != reference formula"

# 2. Ladder variants change exactly one thing
assert not hasattr(make_norm("r1", 16), "alpha")
assert not make_norm("r1b", 16).alpha.requires_grad
assert make_norm("r2", 16).weight is None
x = torch.randn(2, 3, 16) * 10
assert make_norm("r3", 16)(x).abs().max() <= 1 + 1e-6
assert torch.allclose(make_norm("r3i", 16)(x), 0.5 * x)
assert hasattr(make_norm("r3e", 16), "s")

# 3. nanoGPT Shakespeare-char size (reference ~10.65M params, excl. pos-emb)
n = GPT(GPTConfig(vocab_size=65, norm="ln")).num_params()
print(f"LN  params: {n/1e6:.3f}M")
nd = GPT(GPTConfig(vocab_size=65, norm="dyt")).num_params()
print(f"DyT params: {nd/1e6:.3f}M")
assert 10.5e6 < n < 10.8e6

# 4. every kind builds and does a forward/backward; R4 and R5 switches work
for k in ALL_KINDS:
    m = GPT(GPTConfig(n_layer=2, n_embd=48, n_head=2, block_size=16, norm=k))
    i = torch.randint(0, 65, (2, 16)); _, loss = m(i, i); loss.backward()
GPT(GPTConfig(n_layer=2, n_embd=48, n_head=2, block_size=16, norm="dyt", final_norm=False))
GPT(GPTConfig(n_layer=2, n_embd=48, n_head=2, block_size=16, norm="dyt", place="attn"))
print("all tests passed")
