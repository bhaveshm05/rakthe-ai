import torch

# --- tokenizer from step 1 (compact) ---
text = open("input.txt", encoding="utf-8").read()
chars = sorted(set(text))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for ch, i in stoi.items()}
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)

# 1. Whole text as one long tensor of numbers
data = torch.tensor(encode(text), dtype=torch.long)
print("Data shape:", data.shape)

# 2. Split: 90% to learn from, 10% to test on text it has never seen
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

# 3. Settings
block_size = 8    # how many characters the model sees at once (its "context window")
batch_size = 4    # how many examples we practice on in parallel

# 4. Look at what one training example is
x = train_data[:block_size]
y = train_data[1:block_size + 1]
for t in range(block_size):
    context = x[: t + 1]
    target = y[t]
    print(f"when input is {context.tolist()} the target is {target.item()}")

# 5. Function that grabs a random batch
def get_batch(split):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i : i + block_size] for i in ix])
    y = torch.stack([d[i + 1 : i + block_size + 1] for i in ix])
    return x, y

xb, yb = get_batch("train")
print("inputs:", xb.shape)
print(xb)
print("targets:", yb.shape)
print(yb)