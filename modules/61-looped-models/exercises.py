"""Module 61 exercises: the arithmetic of looped models.

Replace each `raise NotImplementedError` with your code, then run `make test N=61`. The lesson compares your
`pointer_jump` with what the tiny looped transformer learned, builds Qwen's looped layer orders with your
`layer_schedule`, prices each loop with your `cost_ratio`, checks your `cross_pass_mix` against the trained adapter,
decides which looped Qwen4 differences are more than noise with your `mcnemar`, and measures how a token limit
tilts a comparison with your `capped_accuracy`.

NumPy in, NumPy (or plain Python) out, except `cross_pass_mix`, which takes and returns jax arrays.
"""
import jax  # noqa: F401  (for your code)
import jax.numpy as jnp  # noqa: F401
import numpy as np  # noqa: F401


# ---------------------------------------------------------------- 1. how many steps a question needs
def pointer_jump(parent, steps, doubling):
    """Where each node's pointer has got to after `steps` rounds, by one of two rules.

    parent: (n,) int array; parent[i] is node i's parent, and a root is its own parent (parent[r] == r).
    Start with p = parent (one hop done before the first round). Then, `steps` times:
      doubling=False:  p[i] ← parent[p[i]]     (follow one more edge: after s rounds, s + 1 hops)
      doubling=True:   p[i] ← p[p[i]]          (jump to where your pointer's pointer is: hops double each round)
    Return p as an (n,) int array. steps=0 returns parent itself. Because roots point to themselves, extra rounds
    never move a pointer past its root. Example: the chain parent = [0, 0, 1, 2, 3, 4] (5 → 4 → … → 0), steps=2:
    following (3 hops) → [0, 0, 0, 0, 1, 2]; doubling (4 hops) → [0, 0, 0, 0, 0, 1].
    """
    raise NotImplementedError


# ---------------------------------------------------------------- 2. which layers run, in which order
def layer_schedule(n_layers, start, stop, passes):
    """The stored layer that runs at each step of a looped model, as a list of ints.

    Layers 0 .. n_layers-1 run in order, except that the block start .. stop-1 (0 <= start < stop <= n_layers)
    runs `passes` times in a row before the model moves on. passes=1 gives list(range(n_layers)).
    Example: layer_schedule(6, 2, 4, 3) → [0, 1, 2, 3, 2, 3, 2, 3, 4, 5]. Length: n_layers + (passes-1)·(stop-start).
    """
    raise NotImplementedError


# ---------------------------------------------------------------- 3. what a loop costs
def cost_ratio(per_layer, schedule, fixed=0.0):
    """Compute per token of the looped model divided by the original's.

    per_layer: (n_layers,) work per token of each stored layer (FLOPs, or active parameters, which is
    proportional). schedule: a list like layer_schedule's output. fixed: work outside the layers (embedding,
    output head) that runs once either way. Return a float:
        (fixed + Σ_{s in schedule} per_layer[s]) / (fixed + Σ per_layer).
    """
    raise NotImplementedError


# ---------------------------------------------------------------- 4. how much of the second pass to keep
def cross_pass_mix(h1, h2, gate, U, V):
    """Combine the residual stream after one pass through a block (h1) with the stream after a second (h2):

        Δ = h2 − h1;   out = h1 + gate ⊙ Δ + (Δ @ U) @ V

    h1, h2: (..., d). gate: (d,), broadcast over leading axes. U: (d, r), V: (r, d), a rank-r map. Compute in float32
    and return float32 of h1's shape. gate = 0 and V = 0 give h1 (the second pass ignored); gate = 1, V = 0 give h2
    (a plain loop). This is a simplified version of Titus's "cross-pass mixer".
    """
    raise NotImplementedError


# ---------------------------------------------------------------- 5. is the difference real?
def mcnemar(a_correct, b_correct):
    """McNemar's exact test for two models answering the same questions.

    a_correct, b_correct: (n,) bool arrays, question i answered right by A, by B. Only the questions they disagree
    on carry information: b_only = # right for B and wrong for A, a_only = # the reverse. If the models were
    equally good, each disagreement is a fair coin flip, so with m = b_only + a_only the two-sided p-value is
        p = min(1, 2 · P(X ≤ min(b_only, a_only))),   X ~ Binomial(m, 1/2).
    Return a dict {"b_only": int, "a_only": int, "p": float}. With no disagreements, p = 1.0.
    Example: b_only=1, a_only=9 → p = 2·(1 + 10)/1024 = 0.0215.
    """
    raise NotImplementedError


# ---------------------------------------------------------------- 6. what the token limit does to a score
def capped_accuracy(correct, tokens, caps):
    """Accuracy of a thinking model at several token limits, from one run with a generous limit.

    correct: (n,) bool, question i answered right in that run. tokens: (n,) int, the tokens the answer took
    (thinking included). caps: (k,) int, the limits to try. A question counts as right under limit c only if it was
    right AND took at most c tokens (tokens == c still counts: the answer fit). Return a (k,) float64 array of the
    fraction of the n questions right under each limit. Accuracy never falls as the limit rises, and for any limit
    at or above tokens.max() it equals correct.mean().
    Example: correct = [T, T, F, T], tokens = [100, 900, 50, 400], caps = [100, 500, 1000] → [0.25, 0.5, 0.75].
    """
    raise NotImplementedError
