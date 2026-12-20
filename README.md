# Rakthe AI

A small GPT built from scratch to learn how language models work, plus a local chat app that runs an open-source model on my own Mac.

I wanted to understand what is actually inside an LLM, not just call one through an API. So this project has two parts:

1. **`scratch_gpt/`**: a character-level GPT (0.82M parameters) written in PyTorch and trained on Shakespeare. It shows how tokenization, self-attention, transformer blocks, training and sampling work.
2. **`app/`**: a chat assistant with a streaming web interface, built with Flask and [Ollama](https://ollama.com), running `qwen2.5:3b` locally. Nothing you type leaves the machine.

![Rakthe AI chat](docs/chat1.png)

<details>
<summary>More screenshots</summary>

![Chat example 2](docs/chat2.png)
![Chat example 3](docs/chat3.png)
![Chat example 4](docs/chat4.png)

</details>

## An honest note on how the two parts relate

The model I trained from scratch is **not** the model behind the chat app. A 0.82M-parameter model trained on 1MB of text can imitate the shape of Shakespeare, but it cannot answer questions. The chat app uses a pretrained open model (Qwen2.5 3B), which is about 3,600 times larger and was trained by others on far more data.

Each part has a different job: the scratch model shows I understand the internals, and the app shows I can build a usable product around a model.

## Part 1: GPT from scratch

### What I built

| Piece | What it does |
|---|---|
| Tokenizer | Character-level, 65 unique characters in the training text |
| Embeddings | Token embeddings plus learned position embeddings |
| Self-attention | Causal (masked) multi-head attention with queries, keys and values |
| Transformer block | Attention, then a feed-forward layer, with residual connections and layer norm |
| Training loop | Cross-entropy loss, AdamW optimizer, train/validation split |
| Sampling | Temperature and top-k generation |

### Setup and settings

| Setting | Value |
|---|---|
| Training data | Tiny Shakespeare, 1,115,394 characters (90% train, 10% validation) |
| Parameters | 0.82M |
| Context window | 64 characters |
| Embedding size | 128 |
| Layers / heads | 4 / 4 |
| Batch size | 32 |
| Learning rate | 1e-3 (AdamW), dropout 0.1 |
| Training steps | 3,000 |
| Hardware | MacBook Air, Apple GPU via PyTorch MPS |

### Results

| Model | Final training loss | Final validation loss |
|---|---|---|
| Bigram baseline (looks 1 character back) | about 2.4 | not measured |
| Mini GPT (this project) | 1.48 | 1.67 |

Mini GPT training curve (loss measured every 500 steps):

| Step | Train | Validation |
|---|---|---|
| 0 | 4.3354 | 4.3353 |
| 500 | 1.9615 | 2.0249 |
| 1000 | 1.7242 | 1.8607 |
| 1500 | 1.6145 | 1.7842 |
| 2000 | 1.5508 | 1.7400 |
| 2500 | 1.5197 | 1.7086 |
| 3000 | 1.4791 | 1.6714 |

The validation loss is a little higher than the training loss, which is mild overfitting on a small dataset.

The bigram baseline figure comes from the loss printed on single training batches, so it is approximate.

### Sample output

```
BROKE:
What poor to my lord,
Than the royalls of thine, dructedful you one,
Hanrable is a set's this sings is with a class,
Hird in brow this such a their friends of that be.

DUKE VINCENTIO:
How hath usan the still contents offices, or seed,
```

The model learned the script format (speaker names followed by colons, short lines) and many real words, but it also invents words and the text has no meaning. That is expected for a model this small.

### Run it

```bash
cd scratch_gpt
python -m venv venv
source venv/bin/activate
pip install torch numpy

python step1_tokenizer.py   # downloads the data and tests the tokenizer
python step2_data.py        # builds training batches
python step3_bigram.py      # simplest model, used as a baseline
python step4_attention.py   # self-attention demo with printed weights
python step5_gpt.py         # trains the full GPT and saves model.pt
```

`model.py` holds the model classes separately from the training code so they can be imported for inference.

## Part 2: Local chat assistant

### What it does

- Streams answers token by token from a local model
- Keeps conversation context and saves chat history in the browser (`localStorage`)
- Renders Markdown, with syntax-highlighted code blocks and a copy button
- Stop button to cancel a response
- Light and dark theme, and a layout that works on phones

### How it works

```
Browser (index.html)  ->  Flask server (server.py)  ->  Ollama (qwen2.5:3b)
        <- streamed text <-                         <- streamed tokens <-
```

The page sends the full conversation to `/chat` on every message, because the model itself has no memory between requests. The server adds a system prompt that gives the assistant its name and tone, then forwards the request to Ollama and streams the reply back.

### Run it

1. Install [Ollama](https://ollama.com) and download the model:
   ```bash
   brew install ollama
   brew services start ollama
   ollama pull qwen2.5:3b
   ```
2. Start the app:
   ```bash
   cd app
   python -m venv venv
   source venv/bin/activate
   pip install flask requests
   python server.py
   ```
3. Open http://127.0.0.1:5001

If your machine is short on memory, use a smaller model such as `qwen2.5:1.5b` and change `MODEL` in `server.py` (and `MODEL_LABEL` in `index.html`).

## Project structure

```
.
├── app/
│   ├── server.py              # Flask server that streams from Ollama
│   └── index.html             # chat interface (HTML, CSS, JavaScript)
└── scratch_gpt/
    ├── step1_tokenizer.py
    ├── step2_data.py
    ├── step3_bigram.py
    ├── step4_attention.py
    ├── step5_gpt.py           # full model and training
    └── model.py               # model classes for inference
```

## Limitations

- **The assistant is not fine-tuned.** Its personality comes from a system prompt, and its knowledge comes from the base model.
- **A 3B model is limited.** It can make facts up, and it is weaker than large hosted models at hard reasoning.
- **No document search yet.** It does not know anything about my own files or data.
- **Single user and local only.** There are no accounts, authentication or deployment.
- **The scratch GPT is a learning model.** It cannot follow instructions or hold a conversation.
- **Check the model license.** Review the license of the Qwen model you use before any commercial use.

## Ideas for next steps

These are not built yet:

- Retrieval over my own documents, so the assistant can answer questions about my projects
- Tool calling, for example connecting it to my MCP server
- A LoRA fine-tune of a small open model on a custom dataset
- Training the scratch GPT on a more interesting dataset than Shakespeare

## What I learned

- A language model predicts the next token, and that one objective is enough to learn grammar, structure and facts when the model and data are large enough.
- Self-attention with a causal mask is what lets each position use earlier context. Before it, my bigram model only saw one character back, and the loss stalled at about 2.4.
- Reading loss curves: comparing training and validation loss shows whether a model is learning or memorizing.
- Why chat apps resend the whole conversation: the model is stateless.
- Scale matters more than anything in the code. The same architecture gives gibberish at 0.8M parameters and a useful assistant at 3B.

## Credits and how this was built

- The scratch GPT follows the approach taught in Andrej Karpathy's ["Let's build GPT"](https://www.youtube.com/watch?v=kCc8FmEb1nY) lecture and the architecture from the paper ["Attention Is All You Need"](https://arxiv.org/abs/1706.03762).
- The training text is the Tiny Shakespeare dataset from Karpathy's [char-rnn](https://github.com/karpathy/char-rnn) repository.
- The chat model is [Qwen2.5](https://huggingface.co/Qwen) by Alibaba Cloud, run through [Ollama](https://ollama.com).
- I built this step by step with an AI assistant (Claude) as a tutor, running and testing each stage myself and working through the concepts as I went.

## Author

**Bhavesh M Rakthe**
Portfolio: [rakthe.app](https://rakthe.app) · GitHub: [bhaveshm05](https://github.com/bhaveshm05)

## License

MIT License

Copyright (c) 2026 Bhavesh M Rakthe

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.


---

## 💖 Support & Sponsorship

If you find this project helpful, consider supporting its development:

[![Sponsor on GitHub](https://img.shields.io/badge/Sponsor-GitHub-ea4aaa?style=for-the-badge&logo=github)](https://github.com/sponsors/bhaveshm05)
[![Support via Razorpay](https://img.shields.io/badge/Support-Razorpay%20(UPI%20%2F%20Cards)-02042B?style=for-the-badge&logo=razorpay)](https://rzp.io/rzp/4UMdPysh)
