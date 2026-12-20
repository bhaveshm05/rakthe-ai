import torch
import torch.nn as nn
from torch.nn import functional as F

torch.manual_seed(1337)

# --- data + tokenizer (same as before) ---
text = open("input.txt", encoding="utf-8").read()
chars = sorted(set(text))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for ch, i in stoi.items()}
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)

data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]

block_size = 8
batch_size = 32

def get_batch(split):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i : i + block_size] for i in ix])
    y = torch.stack([d[i + 1 : i + block_size + 1] for i in ix])
    return x, y

# --- the model ---
class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        # a table: for each character, a row of scores for every possible next character
        self.table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        logits = self.table(idx)  # shape (batch, time, vocab_size)
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(idx)
            logits = logits[:, -1, :]               # scores for the LAST position only
            probs = F.softmax(logits, dim=-1)       # scores -> probabilities
            next_id = torch.multinomial(probs, 1)   # sample one character
            idx = torch.cat((idx, next_id), dim=1)  # append it and repeat
        return idx

model = BigramLanguageModel(vocab_size)

# --- generate BEFORE training ---
start = torch.zeros((1, 1), dtype=torch.long)  # begin with character 0 (newline)
print("BEFORE training:")
print(decode(model.generate(start, 200)[0].tolist()))

# --- train ---
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

for step in range(3001):
    xb, yb = get_batch("train")
    logits, loss = model(xb, yb)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 500 == 0:
        print(f"step {step}: loss {loss.item():.4f}")

# --- generate AFTER training ---
print("\nAFTER training:")
print(decode(model.generate(start, 300)[0].tolist()))