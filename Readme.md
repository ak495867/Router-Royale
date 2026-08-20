# Router Royale: A Tiny MoE LLM Training Lab

> *"Why make one feed-forward network do all the work when four can fight over every token like a televised talent show?"*

##  The Concept

Ever wondered if you could train a **Mixture-of-Experts language model** without renting a GPU cluster, selling a kidney, or whispering sweet nothings to a trillion-parameter checkpoint? Router Royale is a compact, educational implementation of a decoder-only Transformer with multiple feed-forward experts and a learned router.

Instead of sending every token through one identical feed-forward network, the model asks a tiny routing layer to choose which expert gets the token. The result is a small but genuine sparse MoE: several experts exist, but each token activates only one of them. This is the same broad conditional-computation idea that makes sparse MoE models attractive for scaling model capacity while limiting the active computation per token.[1] [2]

This project is intentionally honest about its size. It is a **working laboratory**, not a claim that 1,000 toy training steps will produce a frontier model. The point is to make the mechanism visible, debuggable, and runnable in a free Colab or Kaggle GPU session.

---

##  Core Philosophy

| Feature | Description |
|---------|-------------|
| **Small Enough to Run** | Designed for a normal hosted notebook GPU instead of a secret hyperscale facility |
| **Actually Sparse** | Every token is routed to one selected expert in each MoE layer |
| **No Router Mysticism** | Routing shares and auxiliary loss are printed so you can see what the model is doing |
| **Explainable by Construction** | The code favors readable tensor operations over mysterious fused-kernel wizardry |
| **Load-Balance Aware** | The router is penalized when it tries to turn one expert into a permanent employee |
| **Colab/Kaggle Ready** | Paste the cells in order, turn on a GPU, and let the tiny machine begin its little career |
| **Research-Minded** | The README distinguishes an educational prototype from production-scale MoE infrastructure |

---

##  What This Notebook Builds

The notebook trains a character-level, decoder-only language model on Tiny Shakespeare. The Transformer backbone uses causal self-attention, while each block replaces its usual feed-forward network with four independent experts. A top-1 router chooses exactly one expert per token, and a balancing term encourages the traffic to be distributed across the experts.

| Component | Notebook choice | Why it exists |
|-----------|-----------------|---------------|
| Tokenizer | Character-level | Minimal moving parts; every character gets an integer ID |
| Dataset | Tiny Shakespeare | Small enough for a demo and large enough to show learning behavior |
| Backbone | Decoder-only Transformer | Predicts the next token from previous context |
| Attention | Causal multi-head attention | Lets each token read the past without peeking at the future |
| Experts | Four feed-forward networks | Gives the model several possible transformation paths |
| Router | Learned top-1 classifier | Selects one expert for every token |
| Balance loss | Switch-style auxiliary penalty | Discourages expert collapse and token-routing traffic jams |
| Output | Character-level text generation | Lets you inspect whether the model learned local structure |

---

##  Why Mixture-of-Experts Instead of Just One Network?

A dense Transformer applies the same feed-forward parameters to every token. An MoE layer stores multiple feed-forward networks and uses a router to select among them. The attention layers remain shared, but the feed-forward computation becomes conditional. Hugging Face describes this pattern as replacing dense feed-forward layers with sparse MoE layers containing experts plus a learned gate or router.[2]

The benefit is not free magic. All experts still occupy memory, and a naïve implementation can be slower than a dense model because dispatching tokens is awkward. The educational implementation here deliberately uses simple boolean masks and a Python loop. That makes it readable and slow in exactly the way a teaching example is allowed to be slow.

---

##  Training Methodology

### The Learning Task

The model receives a sequence of characters and learns to predict the next character at every position. The input sequence is shifted by one position to create the target sequence. This is standard autoregressive language-model training, wearing a tiny character-shaped hat.

### The Routing Mechanism

For each token representation, the router produces one logit per expert. A softmax converts those logits to probabilities. The top-probability expert receives the token, processes it through its own feed-forward network, and returns an output weighted by the router confidence.

### The Anti-Collapse Mechanism

Routing can become unbalanced: one expert can become popular while the others stand around collecting dust. The notebook computes the fraction of tokens sent to every expert and the average router probability assigned to every expert. Their interaction forms an auxiliary load-balancing loss. The total objective is:

\[
\mathcal{L}_{total} = \mathcal{L}_{next-token} + \lambda \mathcal{L}_{balance}
\]

Switch Transformers use simplified top-1 routing and a balancing objective for similar reasons: routing fewer experts reduces computation and communication, while the auxiliary term encourages more uniform expert usage.[1]

### The Evaluation Rule

This is a demonstration, so the validation split is simple: the final 10% of the downloaded corpus is held out. That is enough to show the training loop and detect obvious overfitting. It is not a substitute for a serious language-model evaluation suite.

---

##  Expected Demo Outcome

Do not expect Shakespearean theater to emerge from 1,000 steps with the authority of a literary ghost. Do expect the model to reduce loss, learn common character transitions, imitate punctuation and line formatting, and produce increasingly structured samples. The exact result depends on the runtime, random seed, training duration, and whether the internet decides to be cooperative.

| Observation | Healthy interpretation | Panic level |
|-------------|------------------------|------------|
| Training loss decreases | The model is learning patterns from the corpus | Low |
| Validation loss decreases more slowly | The model is generalizing some local structure | Low |
| One expert receives nearly every token | The router may be collapsing | Medium to high |
| Generated text is nonsense early on | Completely normal for a tiny model | Low |
| Generated text repeats one character forever | Temperature, training, or routing may need attention | Medium |
| CUDA out-of-memory | The model is too ambitious for the current GPU | Annoying, not existential |

---

##  Technical Specifications

### Model Configuration

| Setting | Default value | Meaning |
|---------|---------------|---------|
| Vocabulary | Corpus-dependent | One ID per unique character |
| Context length | `128` | Characters visible to the model at once |
| Embedding width | `128` | Hidden-state dimensionality |
| Attention heads | `4` | Parallel attention subspaces |
| Transformer blocks | `4` | Repeated attention-plus-MoE layers |
| Experts per block | `4` | Independent feed-forward networks |
| Routing | Top-1 | One selected expert per token |
| Auxiliary loss weight | `0.01` | Strength of the balancing penalty |
| Optimizer | AdamW | Adaptive optimizer with decoupled weight decay |
| Training steps | `1000` | Short demo run; increase for better samples |

### Hardware Expectations

A free notebook GPU should handle the default configuration comfortably. If the runtime only offers a CPU, the code still works, but it may train with the speed and emotional energy of a fax machine. Reduce `batch_size`, `block_size`, and `max_iters` when experimenting on CPU.

---

##  Notebook Runbook

Open a new notebook in [Google Colab](https://colab.research.google.com/) or [Kaggle Notebooks](https://www.kaggle.com/code), enable a GPU, and run the following cells from top to bottom. The first cell installs dependencies. The remaining cells download data, construct the model, train it, inspect routing, generate text, and save a checkpoint.

The code is intentionally written as notebook cells rather than as a single opaque script. You can stop after model construction, modify the number of experts, print routing statistics, or replace the corpus without performing archaeological excavation inside a 500-line training file.

## Cell 1 — Install the tiny pile of dependencies

```python
# We are installing the boring plumbing first so the glamorous neural network
# does not trip over a missing package later. This is the ceremonial opening act.
!pip -q install -U torch requests numpy
```

## Cell 2 — Imports, seed, device, and knobs

```python
# Import the things that will make our little language creature move.
import math
import random
import requests
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Reproducibility: not perfect cosmic determinism, but enough to make reruns
# less like rolling dice in a haunted casino.
seed = 1337
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

# Hosted notebooks are usually dramatically happier with a GPU.
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)
if device == "cuda":
    print(torch.cuda.get_device_name(0))

# The following settings are deliberately small. They are training knobs,
# not sacred commandments carved into the GPU temple wall.
batch_size = 32
block_size = 128       # Number of characters the model sees at once.
n_embd = 128           # Width of the hidden representation.
n_head = 4             # Attention heads; n_embd must divide evenly by this.
n_layer = 4            # Number of Transformer blocks.
n_experts = 4          # Number of feed-forward experts per MoE layer.
dropout = 0.1
learning_rate = 3e-4
max_iters = 1000
eval_interval = 100
```

## Cell 3 — Download a small text corpus

```python
# Tiny Shakespeare is a compact character-level corpus commonly used for
# toy language-model experiments. We fetch it at runtime so the notebook is
# self-contained instead of demanding that you manually upload a text file.
url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"

try:
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    text = response.text
    print("Downloaded characters:", len(text))
except Exception as error:
    # If the network is being dramatic, keep the notebook runnable with a
    # fallback corpus. It is tiny, but at least the model can still learn.
    print("Download failed:", error)
    text = ("To be, or not to be, that is the question.\n" * 5000)

# Keep the demo manageable. For a real run, replace this with your cleaned,
# licensed corpus and do not blindly train on random internet sludge.
text = text[:1_000_000]
print(text[:500])
```

## Cell 4 — Build a character tokenizer and train/validation splits

```python
# Character tokenization is gloriously unsophisticated: every distinct
# character receives an integer ID. It is slow and not how serious LLMs are
# normally tokenized, but it lets us see the entire training pipeline clearly.
chars = sorted(list(set(text)))
vocab_size = len(chars)

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

def encode(s):
    return [stoi[c] for c in s]

def decode(ids):
    return "".join(itos[int(i)] for i in ids)

# Convert the corpus to a single long tensor of token IDs.
data = torch.tensor(encode(text), dtype=torch.long)

# The validation split is held out so we can detect whether the model is
# learning patterns or merely memorizing the training buffet.
split = int(0.9 * len(data))
train_data = data[:split]
val_data = data[split:]

print("vocab size:", vocab_size)
print("train tokens:", len(train_data))
print("validation tokens:", len(val_data))
```

## Cell 5 — Sample batches for next-token prediction

```python
def get_batch(split_name):
    """Return input tokens x and one-position-shifted targets y."""
    source = train_data if split_name == "train" else val_data

    # Each random starting point creates a chunk of context. The target is the
    # same chunk shifted one character to the right: predict the next token.
    starts = torch.randint(len(source) - block_size - 1, (batch_size,))
    x = torch.stack([source[i : i + block_size] for i in starts])
    y = torch.stack([source[i + 1 : i + block_size + 1] for i in starts])
    return x.to(device), y.to(device)

xb, yb = get_batch("train")
print("x shape:", xb.shape)
print("y shape:", yb.shape)
print("decoded example:", decode(xb[0].tolist()[:120]))
```

## Cell 6 — Define the causal self-attention layer

```python
class CausalSelfAttention(nn.Module):
    """Multi-head self-attention that cannot peek into future tokens."""

    def __init__(self, n_embd, n_head, dropout):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd)
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = dropout

    def forward(self, x):
        B, T, C = x.shape

        # One projection produces queries, keys, and values. Efficient? Yes.
        # Elegant? Also yes. Slightly suspicious? Naturally.
        q, k, v = self.qkv(x).split(C, dim=-1)

        # Reshape to [batch, heads, time, head_dim].
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # is_causal=True applies the triangular future-blocking mask. The
        # model is allowed to know the past, not to receive spoilers from the
        # next character like a cheating little oracle.
        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)
```

## Cell 7 — Define one expert and the top-1 MoE layer

```python
class Expert(nn.Module):
    """A normal Transformer feed-forward network wearing an expert nametag."""

    def __init__(self, n_embd, dropout):
        super().__init__()
        hidden = 4 * n_embd
        self.net = nn.Sequential(
            nn.Linear(n_embd, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Top1MoE(nn.Module):
    """A readable top-1 sparse Mixture-of-Experts feed-forward layer."""

    def __init__(self, n_embd, n_experts, dropout):
        super().__init__()
        self.n_experts = n_experts
        self.experts = nn.ModuleList(
            [Expert(n_embd, dropout) for _ in range(n_experts)]
        )

        # The router is a tiny learned classifier. For every token, it emits
        # one logit per expert, then softmax turns those logits into routing
        # probabilities.
        self.router = nn.Linear(n_embd, n_experts, bias=False)

    def forward(self, x):
        B, T, C = x.shape

        # Router math is intentionally performed in float32. Exponentials and
        # softmax are where low precision can get spicy, and not in the fun way.
        router_logits = self.router(x.float())
        router_probs = F.softmax(router_logits, dim=-1)

        # Top-1 routing: one token, one chosen expert. The gate value remains
        # attached so the selected expert output is softly weighted.
        top1_prob, top1_idx = router_probs.max(dim=-1)

        # Flatten the batch and sequence dimensions so we can dispatch tokens
        # with simple boolean masks. This is readable educational code; a
        # production implementation would use fused kernels and token packing.
        flat_x = x.reshape(B * T, C)
        flat_expert_idx = top1_idx.reshape(B * T)
        flat_out = torch.zeros_like(flat_x)

        # Each expert receives only the tokens assigned to it. If an expert
        # receives zero tokens, we politely skip it instead of feeding it an
        # empty tensor and hoping the universe handles the vibes.
        for expert_id, expert in enumerate(self.experts):
            token_mask = flat_expert_idx == expert_id
            if token_mask.any():
                flat_out[token_mask] = expert(flat_x[token_mask])

        # Reweight by the router confidence and restore [B, T, C].
        y = flat_out.view(B, T, C) * top1_prob.unsqueeze(-1)

        # Fraction of tokens dispatched to each expert. This is the “please do
        # not let one expert become a totalitarian regime” measurement.
        tokens_per_expert = F.one_hot(
            top1_idx, num_classes=self.n_experts
        ).float().mean(dim=(0, 1))

        # Mean probability mass assigned to each expert by the router.
        router_prob_per_expert = router_probs.mean(dim=(0, 1))

        # Switch-style auxiliary load-balancing loss. When routing is roughly
        # uniform, both vectors are close to 1/n_experts and this term is small.
        # If one expert gets all the attention, the loss gets loud about it.
        aux_loss = self.n_experts * torch.sum(
            tokens_per_expert * router_prob_per_expert
        )

        stats = {
            "tokens_per_expert": tokens_per_expert.detach(),
            "router_prob_per_expert": router_prob_per_expert.detach(),
        }
        return y, aux_loss, stats
```

## Cell 8 — Assemble the Transformer block and MoE language model

```python
class TransformerBlock(nn.Module):
    def __init__(self, n_embd, n_head, n_experts, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.moe = Top1MoE(n_embd, n_experts, dropout)

    def forward(self, x):
        # Pre-norm residual architecture: normalize, transform, add skip.
        x = x + self.attn(self.ln1(x))
        moe_out, aux_loss, stats = self.moe(self.ln2(x))
        x = x + moe_out
        return x, aux_loss, stats


class TinyMoEGPT(nn.Module):
    def __init__(
        self,
        vocab_size,
        block_size,
        n_embd,
        n_head,
        n_layer,
        n_experts,
        dropout,
        aux_loss_weight=0.01,
    ):
        super().__init__()
        self.block_size = block_size
        self.n_layer = n_layer
        self.aux_loss_weight = aux_loss_weight

        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(n_embd, n_head, n_experts, dropout)
                for _ in range(n_layer)
            ]
        )
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)

        # Weight tying saves parameters and is a classic language-model move.
        self.lm_head.weight = self.token_embedding.weight
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.block_size, "Sequence is longer than block_size."

        positions = torch.arange(T, device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(positions)[None, :, :]

        total_aux_loss = torch.zeros((), device=idx.device)
        routing_stats = []

        for block in self.blocks:
            x, aux_loss, stats = block(x)
            total_aux_loss = total_aux_loss + aux_loss
            routing_stats.append(stats)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        if targets is None:
            loss = None
        else:
            # Flatten [B, T, vocab] into [B*T, vocab] for cross-entropy.
            language_model_loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1)
            )

            # Average the auxiliary penalty across MoE layers, then add it to
            # the language-model loss. The model now learns language and learns
            # not to route every token to the same unfortunate expert.
            balanced_aux_loss = total_aux_loss / self.n_layer
            loss = language_model_loss + self.aux_loss_weight * balanced_aux_loss

        return logits, loss, total_aux_loss / self.n_layer, routing_stats

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.9, top_k=50):
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size :]
            logits, _, _, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-5)

            # Top-k sampling keeps generation adventurous without letting the
            # model select every bizarre low-probability character in existence.
            if top_k is not None:
                values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < values[:, [-1]]] = -float("inf")

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_token), dim=1)
        return idx
```

## Cell 9 — Create the model and inspect its size

```python
model = TinyMoEGPT(
    vocab_size=vocab_size,
    block_size=block_size,
    n_embd=n_embd,
    n_head=n_head,
    n_layer=n_layer,
    n_experts=n_experts,
    dropout=dropout,
    aux_loss_weight=0.01,
).to(device)

num_params = sum(p.numel() for p in model.parameters())
print(f"parameters: {num_params / 1e6:.2f}M")

# A quick forward pass catches shape mistakes before we commit to training.
logits, loss, aux_loss, stats = model(xb, yb)
print("logits:", logits.shape)
print("total loss:", float(loss))
print("auxiliary loss:", float(aux_loss))
```

## Cell 10 — Train with validation loss and gradient clipping

```python
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate,
    betas=(0.9, 0.95),
    weight_decay=0.1,
)

@torch.no_grad()
def estimate_loss(eval_iters=20):
    """Average loss over a few fresh batches without storing gradients."""
    model.eval()
    results = {}
    for split_name in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(split_name)
            _, loss, _, _ = model(x, y)
            losses[k] = loss.item()
        results[split_name] = losses.mean().item()
    model.train()
    return results

model.train()
for step in range(max_iters + 1):
    if step % eval_interval == 0 or step == max_iters:
        metrics = estimate_loss()
        print(
            f"step {step:4d} | "
            f"train loss {metrics['train']:.4f} | "
            f"val loss {metrics['val']:.4f}"
        )

    x, y = get_batch("train")
    _, loss, _, _ = model(x, y)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()

    # Gradient clipping is the seatbelt. It does not make the car elegant,
    # but it can stop one wild update from launching training into the sun.
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
```

## Cell 11 — Inspect whether the experts are sharing the workload

```python
# The router is not merely decorative. Let us see where a fresh batch goes.
model.eval()
x, y = get_batch("val")
_, _, _, routing_stats = model(x, y)

for layer_id, layer_stats in enumerate(routing_stats):
    token_share = layer_stats["tokens_per_expert"].cpu().numpy()
    router_share = layer_stats["router_prob_per_expert"].cpu().numpy()
    print(f"layer {layer_id}")
    print("  token share :", np.round(token_share, 3))
    print("  prob share  :", np.round(router_share, 3))

# In a perfectly balanced four-expert world, each expert sees about 25% of
# tokens. Real training will wobble. Wobble is okay; total collapse is spicy.
```

## Cell 12 — Generate text from the trained model

```python
# Start from a prompt made only of characters present in the training corpus.
prompt = "ROMEO: "
unknown = [c for c in prompt if c not in stoi]
if unknown:
    raise ValueError(f"Prompt contains characters not in the tokenizer: {unknown}")

context = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
output = model.generate(
    context,
    max_new_tokens=500,
    temperature=0.85,
    top_k=40,
)

print(decode(output[0].tolist()))
```

## Cell 13 — Save a checkpoint

```python
# Save enough information to reload the model later. The vocabulary mappings
# matter because the model only understands integer IDs, not vibes.
checkpoint = {
    "model_state_dict": model.state_dict(),
    "config": {
        "vocab_size": vocab_size,
        "block_size": block_size,
        "n_embd": n_embd,
        "n_head": n_head,
        "n_layer": n_layer,
        "n_experts": n_experts,
        "dropout": dropout,
        "aux_loss_weight": 0.01,
    },
    "stoi": stoi,
    "itos": itos,
}

torch.save(checkpoint, "tiny_moe_gpt.pt")
print("saved tiny_moe_gpt.pt")
```

##  How to Read the Results

The most important diagnostic is not merely the final generated paragraph. Inspect `tokens_per_expert` from the routing telemetry cell. With four experts, an approximately balanced batch would send roughly one quarter of the tokens to each expert, although real training will wobble. A perfectly equal split is not automatically optimal, and a slightly uneven split is not automatically failure. The real red flag is persistent collapse where one expert receives almost everything.

The auxiliary loss is a pressure term, not a personality transplant. If it is too small, the router may collapse. If it is too large, the router may prioritize equal traffic over useful specialization. Adjust `aux_loss_weight` gradually rather than turning the knob until the dashboard screams.

---

##  Common Failure Modes

### CUDA Out of Memory

Reduce `batch_size` first. If that is not enough, reduce `block_size`, `n_embd`, `n_layer`, or `n_experts`. Sparse activation reduces the amount of expert computation used by each token, but every expert still occupies parameter memory.[2]

### Expert Collapse

If one expert receives nearly all tokens, increase `aux_loss_weight` slightly, lower the learning rate, and train for longer. Keep router calculations in float32, as the notebook does. Router softmax is a numerically sensitive place to become adventurous.[1] [2]

### `nan` Loss

Lower the learning rate, disable any optional mixed precision, verify that the corpus is non-empty, and confirm that the context length is smaller than the available data. Gradient clipping is already included because training without a seatbelt is how the loss gets launched into the sun.

### Slow Training

The dispatch implementation uses boolean masks and a Python loop because those operations are easy to understand. Production systems use fused routing, token packing, capacity limits, distributed expert parallelism, and optimized kernels. The slow loop is a teaching choice, not a performance recommendation.[2]

### Bad Generated Text

A toy character model trained briefly on a small corpus will produce unstable and repetitive text. Increase `max_iters`, use a larger licensed corpus, use a subword tokenizer, tune the learning rate, and compare against a dense baseline. If it still writes the same three characters forever, the model has discovered minimalism.

---

##  What This Is and What It Is Not

### This Is

This is a compact implementation of the core MoE idea: shared Transformer attention, multiple feed-forward experts, learned top-1 token routing, an auxiliary load-balancing objective, and a runnable training loop. It is suitable for learning, tinkering, classroom demonstrations, and making your GPU answer difficult questions about boolean masks.

### This Is Not

This is not a frontier-scale pretraining recipe, a production-serving stack, a distributed expert-parallel implementation, or a claim that sparse models automatically require less memory. It does not include industrial data cleaning, deduplication, evaluation governance, fused dispatch kernels, fault-tolerant distributed training, or the enormous engineering budget required by serious large-language-model training.

> **The honest headline:** this notebook teaches you how the machine works. It does not promise to manufacture an oracle in twelve minutes.

---

## Upgrade Program: From Transparent Prototype to Serious MoE System

The current notebook is the **transparent prototype**. The following upgrades are the path from “I can see the router working” to “this model has a defensible training and evaluation story.” They are not decorative buzzwords. Each one attacks a specific bottleneck: token inefficiency, routing quality, memory pressure, kernel overhead, numerical stability, scale, data quality, or scientific measurement.

### Upgrade overview

| Upgrade | Why it matters | Recommended stage |
|---------|----------------|-------------------|
| **Subword tokenizer** | Makes the model more efficient than character-by-character prediction | Next notebook iteration |
| **Top-2 routing** | Allows each token to combine multiple expert outputs | Next architecture iteration |
| **Expert capacity limits** | Prevents a single expert from receiving an unbounded number of tokens | Required before serious scaling |
| **Fused dispatch** | Replaces the readable Python loop with efficient tensor kernels | Performance pass |
| **Router z-loss** | Adds another possible stabilization mechanism for router logits | Stability pass |
| **Mixed precision** | Reduces memory and can improve throughput when implemented carefully | Hardware optimization |
| **Distributed expert parallelism** | Places experts across devices for larger models | Multi-GPU or cluster stage |
| **Larger licensed corpus** | Gives the model substantially more language to learn | Data pipeline stage |
| **Dense baseline** | Shows whether the MoE design is actually helping for the chosen budget | Mandatory comparison |
| **Evaluation suite** | Measures perplexity and generation behavior beyond vibes | Required before claims |

### 1. Subword tokenizer — stop paying one token per character

The current character tokenizer is excellent for teaching because it has almost no machinery. It is also spectacularly inefficient for real language: the model may need many character steps to represent one word or common word fragment. A subword tokenizer such as BPE or SentencePiece would reduce sequence length, make the context window more useful, and let the model spend its capacity on linguistic units instead of individually contemplating every comma.

The upgrade requires replacing `stoi`, `itos`, `encode`, and `decode` with a tokenizer that has a fixed vocabulary, then changing `vocab_size` to the tokenizer vocabulary size. The embedding and language-model head must be resized accordingly. Train the tokenizer only on data you are permitted to use, reserve special IDs for padding or end-of-document markers if the training format needs them, and save the tokenizer beside the model checkpoint. Do not silently tokenize training data with one vocabulary and validation data with another; that is not experimentation, it is data sabotage.

### 2. Top-2 routing — let a token consult two experts

The current top-1 router sends each token to one expert. Top-2 routing selects the two highest-scoring experts, normalizes their gate weights, runs both experts, and combines their outputs. This can improve representational flexibility because a token can receive two distinct transformations, but it also roughly increases expert compute and makes dispatch more complicated.

A correct top-2 implementation needs to handle duplicate or overlapping assignments, normalize the selected gate weights, and decide what happens when an expert is full. The router statistics should report both first-choice and second-choice traffic. Keep the top-1 version as a baseline; otherwise, a more complicated model can win simply because it spent more computation and then take a victory lap around the laboratory.

### 3. Expert capacity limits — stop the traffic jam before it becomes a pile-up

In the educational implementation, an expert can receive any number of tokens in a batch. That is convenient for a notebook and a terrible rule for statically shaped, distributed training. Capacity limits assign each expert a maximum number of token slots, often derived from the number of tokens, number of experts, and a capacity factor.

When more tokens select an expert than its capacity allows, the implementation must choose a policy: drop overflowed tokens, send them through a residual path, or reroute them when the design supports it. The capacity factor becomes a real hyperparameter. Lower capacity saves memory and communication but can drop more tokens; higher capacity preserves tokens but costs more. Log the overflow percentage, because a model that looks balanced while quietly dropping a large fraction of tokens is wearing a very convincing fake mustache.

### 4. Fused dispatch — retire the Python loop when speed matters

The notebook dispatches tokens by constructing boolean masks and looping over experts. This is intentionally readable. It also introduces Python overhead and repeated indexing operations that can dominate a small model's runtime. A fused implementation packs tokens by expert, applies expert computation in efficient tensor operations, and restores the original token order.

The performance pass should benchmark three pieces separately: router computation, token permutation/dispatch, and expert feed-forward computation. Do not optimize based on vibes. Use a profiler, compare wall-clock tokens per second, and verify that the fused path returns numerically similar outputs to the reference implementation. Keep the simple version as a correctness oracle while optimizing the fast version.

### 5. Router z-loss — give the router a numerical handrail

The auxiliary balancing loss encourages traffic distribution, but it does not directly penalize router logits becoming excessively large. A router z-loss adds a small penalty based on the log-sum-exp magnitude of the router logits. Its job is to discourage unstable logit growth and keep the softmax calculation better behaved, especially when training with lower precision.[1] [2]

Treat the coefficient as a tuning parameter, not a magical constant. Log the router-logit statistics, the balancing loss, the z-loss, and the total loss separately. If the language-model loss improves while the router losses explode, the training run is not secretly “extra powerful”; it is probably becoming numerically feral.

### 6. Mixed precision — use the GPU's talents without feeding it nonsense

Mixed precision can reduce activation memory and improve throughput on hardware with suitable tensor cores. The safe implementation keeps sensitive router operations in float32, uses autocasting for appropriate matrix multiplications, and applies gradient scaling when float16 requires it. bfloat16 is often more forgiving on hardware that supports it, but support varies by accelerator.[1] [2]

Add mixed precision only after the full-precision notebook works. Compare loss curves and routing statistics, not just runtime. A faster training loop that produces NaNs is merely an expensive screensaver. The correct validation sequence is full precision first, mixed precision second, then a comparison of validation loss, expert utilization, overflow rate, and generated samples.

### 7. Distributed expert parallelism — put experts on different devices

A single-device notebook stores every expert on one accelerator. Expert parallelism places different experts on different devices and routes tokens across the network. This allows the total expert parameter count to grow beyond the memory of one GPU, but it introduces communication, synchronization, process management, and failure-recovery problems.

This upgrade belongs after capacity-aware dispatch and profiling. A practical production path is to start from a tested distributed MoE stack rather than inventing collective communication in the middle of a weekend notebook. The implementation must define process groups, exchange routed token batches, execute local experts, and send outputs back to the originating devices. Measure communication time explicitly; otherwise, a model can have fewer local FLOPs and still become slower because the network is now the main character.

### 8. Larger licensed corpus — give the model something besides a snack

Tiny Shakespeare is useful for demonstrating the pipeline, not for teaching broad language competence. A larger corpus increases linguistic coverage and makes the model's capacity meaningful, but data quality now becomes a first-class engineering problem. Clean the data, deduplicate it, document its provenance, preserve licensing information, and split it without leaking near-duplicate text between training and validation.

The upgrade should also add document boundaries, shard metadata, resumable data loading, and a deterministic validation set. Report the number of tokens, filtering rules, tokenizer version, and data cutoff. “I downloaded a lot of text” is not a dataset card, and it will not survive serious review.

### 9. Dense baseline — prove the experts are doing more than adding furniture

An MoE model should be compared against a dense model trained with a comparable data budget and a clearly reported parameter or active-compute budget. The dense baseline should use the same tokenizer, context length, optimizer family, learning-rate schedule, training tokens, random-seed policy, and validation data wherever possible.

Compare validation perplexity, training throughput, peak memory, total parameters, active parameters per token, and generation quality. If the MoE wins only because it has dramatically more active parameters or more training tokens, say so. A baseline is not an enemy; it is the measuring tape that stops the architecture from writing its own press release.

### 10. Evaluation suite — measure more than whether the sample looks dramatic

The first evaluation layer should report validation cross-entropy and perplexity. The second should inspect generation behavior across fixed prompts, temperatures, and random seeds. The third should track routing-specific telemetry: tokens per expert, router probability share, router entropy, auxiliary loss, z-loss if enabled, and overflow percentage if capacity limits are active.

For a more serious study, add held-out domains, contamination checks, exact checkpoint metadata, and task-specific benchmarks appropriate to the intended use. Store generated samples alongside the configuration that produced them. A single cherry-picked paragraph is not an evaluation suite; it is a marketing intern with a screenshot.

### Recommended implementation order

| Phase | Additions | What success looks like |
|-------|-----------|-------------------------|
| **Phase A — Better inputs** | Subword tokenizer and larger licensed corpus | Shorter sequences, documented data, reproducible splits |
| **Phase B — Better routing** | Top-2 routing, capacity limits, router z-loss | Stable utilization, measured overflow, no expert dictatorship |
| **Phase C — Better hardware use** | Mixed precision and fused dispatch | Higher tokens/second without numerical regressions |
| **Phase D — Better science** | Dense baseline and evaluation suite | Claims backed by controlled comparisons |
| **Phase E — Bigger systems** | Distributed expert parallelism | Experts scale across devices with communication profiled |

### Upgrade caveat

Not every item belongs in the same Colab cell. Subword tokenization, top-2 routing, capacity limits, router z-loss, mixed precision, dense baselines, and evaluation metrics are reasonable notebook upgrades. Fused kernels and distributed expert parallelism are systems projects. The README keeps the reference implementation readable on purpose, then names the engineering required to make it fast and large.

---

##  Contributing & Research Collaboration

Useful contributions include adding a dense Transformer baseline, improving the dispatch implementation, adding top-2 routing, adding router visualizations, benchmarking different expert counts, and testing the model on a properly licensed corpus. If you publish results, report the dataset, tokenizer, hardware, training steps, random seed, validation method, and routing statistics. Otherwise, the numbers are wearing fake mustaches.

---

##  License & Usage

This repository-style README is intended for **research and educational purposes**. Before training on a new corpus, verify that you have the right to use it. The model code and the dataset are separate things with separate obligations.

### What This Is Good For

It is a useful demonstration of sparse conditional computation, Transformer block construction, router behavior, auxiliary balancing loss, and the practical differences between an educational implementation and a production system.

### What This Does Not Guarantee

It does not guarantee high-quality language generation, balanced routing under every configuration, training stability on every dataset, low memory use, or suitability for deployment. The model is small, the code is intentionally transparent, and the GPU is doing its best.

---

##  Conclusion

Router Royale demonstrates that you can build and train a real, if tiny, Mixture-of-Experts language model inside a hosted notebook. The important result is not a suspiciously confident benchmark score. It is the complete chain of understanding: tokens become hidden states, hidden states meet a router, experts process selected tokens, the balance loss keeps traffic from becoming a disaster, and the language-model loss teaches the system to predict what comes next.

The broader lesson is that MoE models are not just “many models glued together.” They are routing systems with trade-offs. More experts can increase capacity, but they also increase memory and systems complexity. Sparse activation can reduce active computation, but naïve dispatch can erase the speed benefit. Load balancing can prevent collapse, but too much balancing pressure can interfere with specialization. The fun is in measuring the trade-off instead of worshipping the acronym.

*The router chooses. The experts complain. The tokens move on.*

---

##  References

[1]: https://arxiv.org/abs/2101.03961 "Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity"

[2]: https://huggingface.co/blog/moe "Mixture of Experts Explained — Hugging Face"

[3]: https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html "PyTorch scaled dot product attention documentation"

[4]: https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare "Tiny Shakespeare corpus source"

---

**Project status:** Educational prototype with notebook-ready cells  
**Recommended workflow:** Run the notebook, inspect the router statistics, establish a dense baseline, and only then scale the system.
