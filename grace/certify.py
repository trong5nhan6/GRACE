"""Evaluation + statistical certificate (Learn-then-Test, Hoeffding-Bentkus p-values)."""
import math
import numpy as np
import torch
from scipy.stats import binom


def top1(E_q, E_g, same_set=True):
    S = E_q @ E_g.T
    if same_set:
        S.fill_diagonal_(-2)
    return S.argmax(1)


def agreement(E_full, E_comp):
    """fraction of queries whose (leave-one-out) top-1 neighbour is unchanged."""
    return (top1(E_full, E_full) == top1(E_comp, E_comp)).float().mean().item()


def recall_at_1(E, labels):
    nn = top1(E, E)
    return (labels[nn] == labels).float().mean().item()


def margin_certified(E_full, d_true):
    """Deterministic check of the lemma with the TRUE per-image drift d_true (needs the
    compressed forward pass): certified if  2 d_q + d_g1 + max_{g != g1} d_g < m_q.
    Uses the exact max over all competitors whose full-model similarity could be overtaken."""
    S = E_full @ E_full.T
    S.fill_diagonal_(-2)
    s1, g1 = S.max(1)
    cert = torch.zeros(len(S), dtype=torch.bool)
    for q in range(len(S)):
        gap = s1[q] - S[q]                        # >= 0
        need = 2 * d_true[q] + d_true[g1[q]] + d_true    # per competitor
        need[g1[q]] = -1; need[q] = -1
        cert[q] = bool((gap > need).all())
    return cert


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
