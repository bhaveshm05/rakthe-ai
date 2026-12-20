import torch
import torch.nn as nn
from torch.nn import functional as F

torch.manual_seed(1337)
torch.set_printoptions(precision=2, sci_mode=False)

# ---------- Idea 1: each token averages itself and everything before it ----------
T = 4
x = torch.randn(T, 2)            # 4 tokens, 2 numbers each
print("x:\n", x)

tril = torch.tril(torch.ones(T, T))   # lower-triangle of ones
print("\ntril:\n", tril)

wei = tril / tril.sum(1, keepdim=True)  # each row sums to 1
print("\nequal weights:\n", wei)

print("\nout (each row = average of rows up to it):\n", wei @ x)

# ---------- Idea 2: let the data decide the weights (real self-attention) ----------
B, T, C = 4, 8, 32               # batch, tokens, numbers per token
x = torch.randn(B, T, C)
head_size = 16

key   = nn.Linear(C, head_size, bias=False)
query = nn.Linear(C, head_size, bias=False)
value = nn.Linear(C, head_size, bias=False)

k = key(x)      # what each token contains
q = query(x)    # what each token is looking for
v = value(x)    # what each token will hand over

wei = q @ k.transpose(-2, -1) * head_size ** -0.5   # (B, T, T) relevance scores
tril = torch.tril(torch.ones(T, T))
wei = wei.masked_fill(tril == 0, float("-inf"))     # block the future
wei = F.softmax(wei, dim=-1)                        # scores -> weights summing to 1
out = wei @ v                                       # weighted mix of values

print("\nattention weights for one example (8x8):\n", wei[0])
print("\noutput shape:", out.shape)