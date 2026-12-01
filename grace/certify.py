"""Decisions, metrics and the statistical certificate (Learn-then-Test, Hoeffding-Bentkus p-values).

Validity. The certificate needs i.i.d. per-image losses on the certification split B. Both
certified decisions are therefore functions of ONE image given objects fixed before B is seen:
  - prototype:  nearest of K k-means prototypes fitted on split A;
  - retrieval:  nearest item of a FIXED gallery G (a separate split, independent of B and C),
                indexed either with the full model or with the same compressed model.
Conditionally on (A, G) the losses 1[decision_compressed(x) != decision_full(x)] of the
images of B are i.i.d., so  P(risk <= alpha) >= 1 - delta  holds for queries drawn from the same
distribution, against that gallery. (Leave-one-out retrieval inside B, used in an earlier
version, makes every loss depend on all of B and is NOT covered.)
"""
import math
import numpy as np
import torch
from scipy.stats import binom


def nearest(Eq, Ek, exclude_self=False):
    S = Eq @ Ek.T
    if exclude_self:
        S.fill_diagonal_(-2)
    return S.argmax(1)


def recall_at_1(E, labels):
    """standard DML Recall@1 (leave-one-out inside the set); report only, uses labels."""
    return (labels[nearest(E, E, exclude_self=True)] == labels).float().mean().item()


def hb_pvalue(risk_hat, n, alpha):
    """Hoeffding-Bentkus p-value for H0: risk > alpha (Bates et al. 2021)."""
    r = min(risk_hat, alpha)
    def h1(a, b):
        if a == 0:
            return -math.log(1 - b)
        return a * math.log(a / b) + (1 - a) * math.log((1 - a) / (1 - b))
    p_h = math.exp(-n * h1(r, alpha))
    p_b = math.e * binom.cdf(math.ceil(n * risk_hat), n, alpha)
    return min(p_h, p_b, 1.0)


def ltt_fixed_sequence(risks, n, alpha, delta):
    """risks: empirical disagreement of a ladder of models ordered from least to most
    compressed. Returns index of the most compressed model certified with
    P(risk <= alpha) >= 1 - delta (fixed-sequence testing, FWER delta), or -1."""
    chosen = -1
    for i, r in enumerate(risks):
        if hb_pvalue(r, n, alpha) <= delta:
            chosen = i
        else:
            break
    return chosen


def coverage_experiment(loss, alpha, delta, trials=200, seed=0):
    """Empirical validity check on real data. loss: (n, S) 0/1 matrix, per image of the pooled
    certification+report images and per path stage. Each trial splits the images at random in two
    halves, certifies on one with LTT and measures the disagreement of the chosen stage on the
    other. Returns the violation rate (should be <= delta, up to the finite test half) and the
    mean certified stage index / -1 rate."""
    loss = np.asarray(loss, dtype=np.float64)
    n = loss.shape[0]; h = n // 2
    rng = np.random.default_rng(seed)
    viol, chosen = 0, []
    for _ in range(trials):
        p = rng.permutation(n)
        cal, test = loss[p[:h]], loss[p[h:]]
        k = ltt_fixed_sequence(cal.mean(0), h, alpha, delta)
        chosen.append(k)
        if k >= 0 and test[:, k].mean() > alpha:
            viol += 1
    chosen = np.array(chosen)
    return dict(trials=trials, violation_rate=viol / trials, none_rate=float((chosen < 0).mean()),
                chosen=chosen.tolist())
