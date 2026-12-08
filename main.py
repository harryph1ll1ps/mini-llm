from __future__ import annotations # lets the "X | None" type hints work on Python < 3.10

import argparse
import json
import math
import time
import torch
import torch.nn as nn
from torch.nn import functional as F
from dataclasses import dataclass, asdict, field, replace
from pathlib import Path
from typing import Callable, Literal

REPO_ROOT = Path(__file__).resolve().parent

# ===========================
# ===== HYPERPARAMETERS =====
# ===========================

# careful, larger scale needs a GPU so that mac CPU doesnt get cooked


@dataclass
class Config:
    """
    Every knob for a run, in one place.

    This gets passed down into each module instead of the modules reaching
    out to globals, so two models with different settings can exist at once
    (needed for comparing variants in a single run).
    """

    # --- data ---
    batch_size: int = 32                   # how many independent sequences we process in parallel
    block_size: int = 64                   # max context length: how many tokens we predict from
    training_data_proportion: float = 0.9  # train/test split point

    # --- training ---
    max_iters: int = 3000
    eval_interval: int = 500               # how often to stop and measure train/test loss
    eval_iters: int = 50                   # how many batches to average when measuring loss
    learning_rate: float = 1e-3            # small models tolerate a higher LR
                                           # with a schedule this is the PEAK lr, not a constant

    # --- training recipe (see PRESETS) ---
    schedule: str = "warmup_cosine"        # name from SCHEDULES
    warmup_steps: int = 100                # short careful steps while Adam learns what "steep" means
    lr_min: float = 1e-4                   # where the cosine curve lands at max_iters
    grad_clip: float | None = 1.0          # leash on one update's size; None turns clipping off
    weight_decay: float = 0.1              # "use it or lose it" pressure on the weights
    decay_matrices_only: bool = True       # exempt biases + LayerNorm gains (their neutral is 1, not 0)

    # --- model ---
    n_embd: int = 128                      # width of each token's vector
    n_head: int = 4                        # attention heads per block
    n_layer: int = 4                       # number of transformer blocks
    dropout: float = 0.2

    # --- runtime ---
    seed: int = 1
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")

    # --- derived from the corpus, so filled in after tokenisation (not a knob) ---
    vocab_size: int = 0

    @property
    def head_size(self) -> int:
        """ inside a head, each token's vector is compressed from n_embd to head_size """
        return self.n_embd // self.n_head   # splits the embedding dimensions evenly across n_head


# Named recipes. "baseline" reproduces what this repo did before the recipe existed:
# a flat learning rate, no clipping, and AdamW's own default decay applied to every
# parameter (including the LayerNorm gains, which is the thing "modern" fixes).
PRESETS: dict[str, dict] = {
    "baseline": dict(
        schedule="constant",
        grad_clip=None,
        weight_decay=0.01,          # torch.optim.AdamW's default, which we were silently using
        decay_matrices_only=False,
    ),
    "modern": dict(
        schedule="warmup_cosine",
        warmup_steps=100,
        lr_min=1e-4,
        grad_clip=1.0,
        weight_decay=0.1,
        decay_matrices_only=True,
    ),
}


# ===========================
# ===== LR SCHEDULES ========
# ===========================

# A schedule is a pure function of the step: no model, no optimizer, no state.
# That makes it trivial to test and to plot before you trust it.

def constant(step: int, cfg: Config) -> float:
    """ the same stride length for the whole run """
    return cfg.learning_rate


def warmup_cosine(step: int, cfg: Config) -> float:
    """
    Short careful steps, then long strides, then shuffling into the bottom.

    Warmup: Adam sizes each step by comparing the current gradient to how big
    gradients usually are, but on step 0 it has no "usually" - so it would take a
    full-sized step in a direction guessed from one batch. Ramping up avoids that.

    Cosine decay: the learning rate sets how far you move each step, so a big
    stride steps over the bottom of the valley instead of landing in it. Decaying
    lets the model actually settle.
    """
    # --- warmup: ramp linearly up to the peak lr ---
    if cfg.warmup_steps > 0 and step < cfg.warmup_steps:
        return cfg.learning_rate * (step + 1) / cfg.warmup_steps

    # --- cosine decay: peak lr -> lr_min across the remaining steps ---
    decay_steps = max(1, cfg.max_iters - cfg.warmup_steps)
    progress = (step - cfg.warmup_steps) / decay_steps     # 0.0 at the start of decay, 1.0 at the end
    progress = min(1.0, max(0.0, progress))                # clamp, so stepping past max_iters just holds lr_min

    # cos goes 1 -> -1 as progress goes 0 -> 1, so (1 + cos)/2 goes 1 -> 0
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.lr_min + (cfg.learning_rate - cfg.lr_min) * cosine


SCHEDULES: dict[str, Callable[[int, Config], float]] = {
    "constant": constant,
    "warmup_cosine": warmup_cosine,
}


# ===========================
# ===== TRAINING RECIPE =====
# ===========================

@dataclass
class UpdateStats:
    """ what one optimizer update did, so a run can be measured rather than guessed at """
    lr: float
    grad_norm: float   # the size of the update BEFORE clipping
    clipped: bool


def grad_norm(model: nn.Module) -> float:
    """ the single number clipping compares against: the L2 norm over every gradient at once """
    squares = [
        (p.grad.detach() ** 2).sum()
        for p in model.parameters() if p.grad is not None
    ]
    if not squares:
        return 0.0
    return torch.sqrt(torch.stack(squares).sum()).item()


class TrainingRecipe:
    """
    Owns everything about *how* an update is applied: the optimizer, which
    parameters get weight decay, the gradient leash, and the learning rate
    for each step.

    The caller only needs to know: build it with a model, then call
    apply_update(step) after loss.backward(). Keeping the ordering in here
    means a caller cannot get it wrong (clip has to happen after backward
    and before step, which is easy to typo in a training loop).
    """

    def __init__(self, model: nn.Module, cfg: Config) -> None:
        self.model = model
        self.cfg = cfg
        self.lr_at = SCHEDULES[cfg.schedule]
        self.optimizer = torch.optim.AdamW(self._param_groups(model, cfg), lr=cfg.learning_rate)
        self.clip_count = 0   # how many times the leash actually caught something

    @staticmethod
    def _param_groups(model: nn.Module, cfg: Config) -> list[dict]:
        """
        Split the parameters into "gets weight decay" and "doesn't".

        Weight grids are 2D; biases and LayerNorm gains are 1D. That one check
        sorts them. The 1D ones are exempt because a LayerNorm gain's neutral
        setting is 1, not 0 - decaying it toward zero just turns the volume
        down on a knob we added deliberately.
        """
        if not cfg.decay_matrices_only:
            # one group, everything decayed (what AdamW does by default)
            return [{"params": list(model.parameters()), "weight_decay": cfg.weight_decay}]

        decay = [p for p in model.parameters() if p.dim() >= 2]
        no_decay = [p for p in model.parameters() if p.dim() < 2]
        return [
            {"params": decay, "weight_decay": cfg.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]

    def _set_lr(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def apply_update(self, step: int) -> UpdateStats:
        """
        Apply one update. Call this after loss.backward().

        Order matters and is the reason this lives behind one method:
        set the lr for this step -> clip -> step -> clear the gradients.
        """
        lr = self.lr_at(step, self.cfg)
        self._set_lr(lr)

        if self.cfg.grad_clip is not None:
            # clip_grad_norm_ returns the norm BEFORE clipping, and scales every
            # gradient by threshold/norm if it was over - so the direction of the
            # update is preserved exactly and only its length is capped
            measured = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip).item()
            clipped = measured > self.cfg.grad_clip
        else:
            # not clipping, but still measure, so an unclipped run can tell us
            # whether clipping would ever have fired
            measured = grad_norm(self.model)
            clipped = False

        if clipped:
            self.clip_count += 1

        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)

        return UpdateStats(lr=lr, grad_norm=measured, clipped=clipped)


# ============================
# ===== CORPUS RETRIEVAL =====
# ============================

# get the text corpus
with open(REPO_ROOT / 'corpus.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# get the unique characters in the text (vocabulary set)
chars = sorted(list(set(text)))
VOCAB_SIZE = len(chars)

# ===========================
# ===== TOKENISATION ========
# ===========================

# NOTE: Opportunity to enhance. For now, we will just do a new token per char.

# map each character to an integer (token identifier)
char_to_int = { ch:i for i,ch in enumerate(chars) }
int_to_char = { i:ch for i,ch in enumerate (chars) }

def encode(s: str) -> list[int]:
    """ takes a string and maps each character to an integer"""
    return [char_to_int[c] for c in s]

def decode(l: list[int]) -> str:
    """ takes a list of int and outputs a str"""
    return "".join(int_to_char[i] for i in l)


def split_corpus(cfg: Config) -> dict[str, torch.Tensor]:
    """ split the encoded corpus into train and test data """
    encoded_corpus = torch.tensor(encode(text), dtype=torch.long)
    n = int(cfg.training_data_proportion * len(encoded_corpus))
    return {"train": encoded_corpus[:n], "test": encoded_corpus[n:]}


def get_batch(data: torch.Tensor, cfg: Config) -> tuple[torch.Tensor, torch.Tensor]:
    """ get numerous sequences of tokens (x) and the corresponding n+1 target tokens (y) """
    # generate a batch of data of inputs x and targets y
    ix = torch.randint(len(data) - cfg.block_size, (cfg.batch_size, )) # generates B random starting positions with T space available
    x = torch.stack([data[i:i+cfg.block_size] for i in ix]) # get the T tokens to predict from, for the starting point of each B (B,T)
    y = torch.stack([data[i+1:i+cfg.block_size+1] for i in ix]) # shift by 1, since n tokens should predict the n+1 token (B,T)
    x,y = x.to(cfg.device), y.to(cfg.device) # move the tensors onto our computation device
    return x, y


@torch.no_grad() # when running this fn, don't calculate gradients
def estimate_loss(model: nn.Module, splits: dict[str, torch.Tensor], cfg: Config) -> dict[str, float]:
    """
    take a number of random batches and avg their losses

    returns: out = { "train": 1.52, "test": 1.68 }
    """
    out = {}
    model.eval() # put the model in eval mode (some NN's behave differently - here it turns dropout off)

    for split, data in splits.items():
        losses = torch.zeros(cfg.eval_iters) # [0, 0, 0, 0, 0, ..., 0]
        for k in range(cfg.eval_iters):
            X, Y = get_batch(data, cfg)
            _, loss = model(X, Y)
            losses[k] = loss.item() # save the loss number into the array

        # after calculating the loss on eval_iters predictions, take the mean
        out[split] = losses.mean().item()

    model.train() # set the model back to train mode
    return out

# ===========================
# ===== SELF-ATTENTION  =====
# ===========================

class Head(nn.Module):
    " one head of self-attention "

    def __init__(self, cfg: Config, head_size: int) -> None:
        super().__init__()

        # the linear operations that will give the weights for each (B,T) across each "question"/"property" (C = head_size)
        self.key = nn.Linear(cfg.n_embd, head_size, bias=False) # what I contain? - i.e. embd1: [0.5, 0.7, 0.8,..., 0.9]
        self.query = nn.Linear(cfg.n_embd, head_size, bias=False) # what I am searching for?
        self.value = nn.Linear(cfg.n_embd, head_size, bias=False) # what I hand over?

        self.register_buffer('tril', torch.tril(torch.ones(cfg.block_size, cfg.block_size))) # makes the lower triangular matrix

        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Causal self-attention: each token takes a weighted mix of the value
        vectors of itself and earlier tokens, with weights from query·key scores.

        x: (B, T, C = n_embd) embeddings -> returns (B, T, head_size)
        """
        B, T, C = x.shape
        k = self.key(x) # (B, T, C = head_size)
                        # NOTE: C gets transformed from n_embd to head_size
        q = self.query(x) # (B, T, C = head_size)

        # *** DOT PRODUCT OF QUERY AND KEY BECOMES THE WEIGHT ***
        # [1.0, 0.4,-0.9] dot every token's query with every token's key
        # [0.7, 0.3, 1.2] = affinity scores (how much each token in that row cares
        # [0.2, 0.6, 0.2] about each token in that column [same batch]), future still included
        # divide by sqrt(head_size) to ensure weights are appropriately diffuse (see attention formula)
        wei = q @ k.transpose(-2,-1) * k.shape[-1]**-0.5 # (B, T, C) @ (B, C, T) -> (B, T, T)

        # TRIANGLE (tril)
        # [1, 0, 0]
        # [1, 1, 0]
        # [1, 1, 1]
        # MASKED
        # [1, -inf, -inf] turn zeros to -inf using tril
        # [0.7, 0.3,-inf] this prevents any future token from being
        # [0.2, 0.6, 0.2] used to predict the next token after softmax
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf')) # (B, T, T)

        # [1.0, 0.0, 0.0] run softmax: e^z/sum(e^z)
        # [0.6, 0.4, 0.0] each row sums to 1, -infs become 0
        # [0.3, 0.4, 0.3] measures how much each token listens to the prior ones
        wei = F.softmax(wei, dim=-1) # (B, T, T)

        # dropout randomly masks some weights so that the neural net learns sublayers that aggregate in final product
        # see the dropout paper (helps w scale and overfitting)
        wei = self.dropout(wei)

        # what each token actually shares when another token attends to it
        v = self.value(x) # (B, T, C = head_size)

        # *** OUTPUT IS THE NEW CONTEXT-AWARE VECTOR (cols) FOR EACH TOKEN (rows) ***
        # [1.0, 0.0, 0.0]   [1, 4]   [1.0, 4.0] the weighted sum of what the token saw
        # [0.6, 0.4, 0.0] @ [3, 0] = [1.8, 2.4] from previous tokens (v) * how much it cares (wei)
        # [0.3, 0.4, 0.3]   [5, 2]   [3.0, 1.8]
        out = wei @ v # (B, T, T) @ (B, T, C) -> (B, T, C)

        return out


# ===========================
# ===== TRANSFORMER  ========
# ===========================

# NOTE: Opportunity to enhance. For now, we will use a small character-level transformer.

class MultiHeadAttention(nn.Module):
    """
    A head is 1 self-attention unit.
    It has its own 3 linear layers (K, Q, V) & computes its own attention pattern.
    This uses multiple heads of self-attention in parallel.
    Each head can learn to look for something different.
    Results are concatenated for greater info.
    """

    def __init__(self, cfg: Config) -> None:
        super().__init__()

        # creates multiple Heads, each with their own K,Q,V weights
        self.heads = nn.ModuleList([Head(cfg, cfg.head_size) for _ in range(cfg.n_head)])
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Run all self-attention Heads in parallel, where each token takes a weighted mix
        of the value vectors of itself and earlier tokens, with weights from query·key scores.
        Then concatenate the heads and project back to n_embd.

        x: (B, T, C = n_embd) embeddings -> returns (B, T, n_embd)
        """
        # runs x through each head (B, T, C = head_size) and joins them along the last dimension (C)
        out = torch.cat([h(x) for h in self.heads], dim=-1) # (B, T, C = n_head * head_size = n_embd)


        # projection back into the residual pathway (merges the concat head_size weights into something meaningful)
        out = self.proj(out) # (B, T, C = n_embd)

        out = self.dropout(out)

        return out

class FeedForward(nn.Module):
    """
    Self attention is where the tokens see how they interact with one another.
    Feed forward is where each of these tokens then get tuned individually.
    This implementation is a linear layer (expand x4), a non-linearity, then a linear layer (project back).
    """

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.net = nn.Sequential( # do a, then b

            # 4 is what is used in "Attention is all you need"
            # expand token vector into a wider hidden space, off the residual path (B, T, C = 4 * n_embd)
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd), # output = input_emb @ weights.T + bias
                                                   # weights begin random, then get learned in training (loss.backward())
            nn.ReLU(), # turn negatives into zeros

            # projection layer going back into residual pathway (B, T, C = n_embd)
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),

            nn.Dropout(cfg.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        for each token vector independently: blend its numbers into new features (Linear),
        then zero out the negative ones (ReLU), then project back down (Linear)
        x: (B, T, C) -> (B, T, C)
        """
        return self.net(x)

class Block(nn.Module):
    """ Transformer block: communication followed by computation """

    def __init__(self, cfg: Config) -> None:
        super().__init__()

        # communication: run self-attention to get the raw vector numbers
        self.sa = MultiHeadAttention(cfg)

        # computation: ffwd turns the vector numbers into something more useful for predicting the next token
        self.ffwd = FeedForward(cfg)

        # LayerNorm resets each token’s vector to a consistent scale (mean = 0, stdev = 1)
        # before it enters attention or the feed-forward.
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.ln2 = nn.LayerNorm(cfg.n_embd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # residual connections: fork off the main path then connect by addition
        x = x + self.sa(self.ln1(x)) # layer norm (normalisation)
        x = x + self.ffwd(self.ln2(x))
        return x


class TransformerLanguageModel(nn.Module):
    """ A simple language model that predicts the next token from up to block_size previous tokens. """

    def __init__(self, cfg: Config) -> None:
        super().__init__()

        # keep the config so forward() and generate() can read block_size, device etc.
        self.cfg = cfg

        # each token value (row) is mapped to an embedding (columns)
        self.token_embedding_table = nn.Embedding(cfg.vocab_size, cfg.n_embd)

        # each token position (row) is mapped to an embedding (columns)
        self.position_embedding_table = nn.Embedding(cfg.block_size, cfg.n_embd) # needed for attention

        # transformer layers
        self.blocks = nn.Sequential(*[Block(cfg) for _ in range(cfg.n_layer)])

        # final layer norm
        self.ln_f = nn.LayerNorm(cfg.n_embd)

        # the final layer (head) of the lm that converts the context-aware token vector into a score for every vocab
        # initialises a weight for each embedding cell (columns) across each possible vocab token (row) + bias
        # it can then be used as a fn that runs: logits =  x @ weight.T + bias (one score per vocab token, at each position)
                                                         # x is (B, T, N), the output of the transformer blocks
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size) # (B, T, vocab_size)

        # run _init_weights on every submodule (self.apply walks the whole module tree)
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        """
        Start every weight as small random numbers (normal, mean = 0, stdev = 0.02) and every bias at 0.
        PyTorch's default init is larger, so starting small keeps early logits close to uniform
        and makes training start from a lower, more stable loss.
        """
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, tok_sequence: torch.Tensor, target_tokens: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """ Generate logits for the next-token predictions. """

        B, T = tok_sequence.shape

        # turn each tok in the sequence into a position aware vector
        tok_emb = self.token_embedding_table(tok_sequence) # outputs a 3D tensor (B, T, C = n_embd)
        pos = torch.arange(T, device=self.cfg.device) # i.e. torch.arange(3) = tensor([0, 1, 2])
        pos_emb = self.position_embedding_table(pos) # (T, C = n_embd)
        x = tok_emb + pos_emb # (B, T, C = n_embd) - pos_emb gets repeated B times before adding

        # run through transformer layers so each token vector becomes context-aware
        x = self.blocks(x) # (B, T, C)

        # final layer norm before the lm_head
        x = self.ln_f(x) # (B, T, C)

        # runs on each of the (B, T) positions, and produces a logit (score) for each potential output token (C)
        logits = self.lm_head(x) # (B, T, C = vocab_size)

        # calculate the loss based on the logits scores compared to the target tokens
        if target_tokens is None:
            loss = None
        else:
            # need to reshape because of the way pytorch expects cross_entropy() inputs
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            target_tokens = target_tokens.view(B*T)

            # cross-entropy = softmax + Negative Log Likelihood (NLL) loss
            loss = F.cross_entropy(logits, target_tokens)

        return logits, loss

    def generate(self, tok_sequence: torch.Tensor, max_new_toks: int) -> torch.Tensor:
        """
        Given some tokens, repeatedly predict the next token, add it to the sequence, and repeat.
        This is inference/generation, not training. The weights are already trained.
        """
        # tok_sequence is (B, T) array of indices
        for _ in range(max_new_toks): # (1) the _ (2) the cat _ (3) the cat sat _ (4) the cat sat on _ ...

            # crop the tok_sequence to ensure it does not exceed block_size (so that emb tbl does not overflow)
            tok_sequence_cond = tok_sequence[:, -self.cfg.block_size:]

            # calling self runs self.__call__() which does some processing, then calls forward()
            logits, _ = self(tok_sequence_cond) # (B, T, C)

            # focus only on the last time step (we only care about predicting the next token)
            logits = logits[:, -1, :] # becomes (B,C)

            # apply softmax to convert scores into probabilities that sum to 1
            probs = F.softmax(logits, dim=-1) # (B, C)

            # randomly sampling from the distribution (not just taking highest probability token)
            tok_sequence_next = torch.multinomial(probs, num_samples=1) # (B, 1)

            # append newly generated token to the end of the existing sequence
            tok_sequence = torch.cat((tok_sequence, tok_sequence_next), dim=1) # (B, T+1)

        return tok_sequence


# ===========================
# ===== RUN LOGGING  ========
# ===========================

# One directory per run, so two runs can be compared after the fact instead of
# squinting at scrollback. At this size seed noise can be larger than the effect
# being measured, so a single run of each arm proves nothing - hence --seed.

def write_run(run_dir: Path, cfg: Config, rows: list[dict], summary: dict, sample: str) -> None:
    """ dump everything needed to compare this run against another one """
    run_dir.mkdir(parents=True, exist_ok=True)

    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (run_dir / "sample.txt").write_text(sample, encoding="utf-8")

    columns = ["step", "train_loss", "test_loss", "lr", "grad_norm"]
    lines = [",".join(columns)]
    lines += [",".join(f"{row[c]:.6g}" for c in columns) for row in rows]
    (run_dir / "metrics.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ===========================
# ===== TRAINING  ===========
# ===========================

def train(cfg: Config, log_dir: Path | None = None) -> dict:
    """
    Train one model under one config and return its summary.

    Returns the numbers worth comparing between runs, and writes the full
    per-eval trace to log_dir if one is given.
    """
    torch.manual_seed(cfg.seed)

    splits = split_corpus(cfg)
    model = TransformerLanguageModel(cfg).to(cfg.device)
    recipe = TrainingRecipe(model, cfg)

    param_count = sum(p.numel() for p in model.parameters())
    print(param_count / 1e6, "M parameters")

    rows: list[dict] = []
    last_stats = UpdateStats(lr=cfg.learning_rate, grad_norm=0.0, clipped=False)
    peak_grad_norm = 0.0
    started = time.time()

    for step in range(cfg.max_iters):

        # occasionally evaluate the loss on train and test sets
        if step % cfg.eval_interval == 0:
            losses = estimate_loss(model, splits, cfg)
            rows.append(dict(step=step, train_loss=losses["train"], test_loss=losses["test"],
                             lr=last_stats.lr, grad_norm=last_stats.grad_norm))
            print(f"step {step}: train loss {losses['train']:.4f}, test loss {losses['test']:.4f}, "
                  f"lr {last_stats.lr:.2e}, grad norm {last_stats.grad_norm:.3f}")

        # sample a batch of data
        xb, yb = get_batch(splits["train"], cfg)

        # evaluate the loss
        logits, loss = model(xb, yb)

        # calculating this step's gradients (how much should each weight move to reduce the loss)
        loss.backward()

        # the recipe owns the rest: lr for this step, clipping, stepping, clearing gradients
        last_stats = recipe.apply_update(step)
        peak_grad_norm = max(peak_grad_norm, last_stats.grad_norm)

    elapsed = time.time() - started

    # final evaluation after the last training step
    losses = estimate_loss(model, splits, cfg)
    rows.append(dict(step=cfg.max_iters, train_loss=losses["train"], test_loss=losses["test"],
                     lr=last_stats.lr, grad_norm=last_stats.grad_norm))
    print(f"step {cfg.max_iters}: train loss {losses['train']:.4f}, test loss {losses['test']:.4f}")

    # Print: starting from a single token (ID 0) and generate 500 new tokens
    context = torch.zeros((1, 1), dtype=torch.long, device=cfg.device)
    generated = model.generate(context, max_new_toks=500)
    sample = decode(generated[0].tolist())
    print(sample)

    tokens_seen = cfg.max_iters * cfg.batch_size * cfg.block_size
    summary = dict(
        final_train_loss=losses["train"],
        final_test_loss=losses["test"],
        param_count=param_count,
        wall_seconds=round(elapsed, 1),
        tokens_per_sec=round(tokens_seen / elapsed),
        clip_fires=recipe.clip_count,
        peak_grad_norm=round(peak_grad_norm, 3),
        schedule=cfg.schedule,
        seed=cfg.seed,
    )

    if log_dir is not None:
        write_run(log_dir, cfg, rows, summary, sample)
        print(f"wrote {log_dir}")

    return summary


def build_config(args: argparse.Namespace) -> Config:
    """ start from a named preset, then apply any explicit overrides from the CLI """
    cfg = replace(Config(), **PRESETS[args.preset], vocab_size=VOCAB_SIZE)

    if args.seed is not None:
        cfg = replace(cfg, seed=args.seed)
    if args.max_iters is not None:
        cfg = replace(cfg, max_iters=args.max_iters)
    if args.schedule is not None:
        cfg = replace(cfg, schedule=args.schedule)
    if args.warmup_steps is not None:
        cfg = replace(cfg, warmup_steps=args.warmup_steps)
    if args.weight_decay is not None:
        cfg = replace(cfg, weight_decay=args.weight_decay)
    if args.grad_clip is not None:
        clip = None if args.grad_clip.lower() == "none" else float(args.grad_clip)
        cfg = replace(cfg, grad_clip=clip)
    if args.decay_all:
        cfg = replace(cfg, decay_matrices_only=False)

    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the mini GPT under a named training recipe.")
    parser.add_argument("--preset", choices=sorted(PRESETS), default="modern")
    parser.add_argument("--run-name", default=None, help="directory under runs/ to log into")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-iters", type=int, default=None)
    # ablation overrides: peel one piece off a preset at a time
    parser.add_argument("--schedule", choices=sorted(SCHEDULES), default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--grad-clip", default=None, help='a float, or "none" to turn clipping off')
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--decay-all", action="store_true", help="also decay biases and LayerNorm gains")
    parser.add_argument("--no-log", action="store_true", help="do not write anything under runs/")
    args = parser.parse_args()

    cfg = build_config(args)

    log_dir = None
    if not args.no_log:
        name = args.run_name or f"{args.preset}-seed{cfg.seed}"
        log_dir = REPO_ROOT / "runs" / name

    train(cfg, log_dir)


if __name__ == "__main__":
    main()
