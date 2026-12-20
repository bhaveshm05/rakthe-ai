import urllib.request

# 1. Get some training text (tiny Shakespeare, ~1MB). We'll swap in your own data later.
url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
urllib.request.urlretrieve(url, "input.txt")

text = open("input.txt", encoding="utf-8").read()
print("Total characters:", len(text))
print(text[:200])

# 2. Build the vocabulary: every unique character in the text
chars = sorted(set(text))
vocab_size = len(chars)
print("Vocabulary:", "".join(chars))
print("Vocab size:", vocab_size)

# 3. Two lookup tables: character -> number, and number -> character
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for ch, i in stoi.items()}

def encode(s):
    return [stoi[c] for c in s]

def decode(ids):
    return "".join(itos[i] for i in ids)

# 4. Test it
print(encode("hello"))
print(decode(encode("hello")))