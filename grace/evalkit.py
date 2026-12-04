"""Shared evaluation protocol for GRACE and for every external (SOTA) method, so that numbers from
different notebooks are directly comparable.

Splits of the evaluation images (deterministic given the dataset and the sizes):
  A  calibration (unlabelled)          G  retrieval gallery (fixed)
  B  certification queries             C  report queries
Metrics of a compressed encoder f' against the full encoder f (queries = split C):
  r_agree  1[nearest gallery item of f'(q) == that of f(q)]   (gallery embedded by f' if compressed)
  p_agree  1[nearest k-means prototype unchanged]              (prototypes fitted on f(A))
  R1       Recall@1, leave-one-out inside C (standard DML retrieval metric; labels, report only)
  knn      20-NN majority-vote top-1 accuracy of C against labelled G (classification; labels, report only)
  drift    mean ||f'(x) - f(x)||
"""
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from .certify import nearest, recall_at_1


def make_splits(n_total, n_A=1000, n_G=1000, max_imgs=0, seed=0):
    perm = np.random.default_rng(seed).permutation(n_total)
    if max_imgs:
        perm = perm[:max_imgs]
    nA, nG = min(n_A, len(perm) // 4), min(n_G, len(perm) // 4)
    rest = perm[nA + nG:]
    return dict(A=perm[:nA], G=perm[nA:nA + nG], B=rest[:len(rest) // 2], C=rest[len(rest) // 2:])


def knn_predict(Eq, Eg, yg, k=20, n_cls=None):
    k = min(k, len(Eg))
    idx = (Eq @ Eg.T).topk(k, dim=1).indices
    votes = yg[idx]                                                    # (nq, k)
    C = n_cls or int(yg.max()) + 1
    counts = torch.zeros(len(Eq), C).scatter_add_(1, votes, torch.ones_like(votes, dtype=torch.float))
    counts += 1e-3 * F.one_hot(votes[:, 0], C)                         # ties -> nearest neighbour's class
    return counts.argmax(1)


def knn_accuracy(Eq, Eg, yq, yg, k=20):
    return (knn_predict(Eq, Eg, yg, k, int(max(yg.max(), yq.max())) + 1) == yq).float().mean().item()


# Certified decisions (all 0/1 losses of ONE query given the fixed A, G -> i.i.d. over B, LTT applies).
# Agreement with the FULL model's decision; no labels of B/C are used ('knn' uses the gallery's own labels,
# i.e. those of the deployed k-NN classifier).
CERT_TASKS = {
    'retrieval':   'nearest gallery item changed (strict top-1 identity)',
    'retrieval_topk': "returned item not among the full model's top-k gallery items",
    'recall_topk':    "full model's nearest item not in the compressed model's top-k results",
    'prototype':   'nearest k-means prototype changed',
    'prototype_top2': "nearest prototype not among the full model's 2 nearest prototypes",
    'knn':         'k-NN class prediction (gallery labels) changed',
}


class Reference:
    """Full-model embeddings of A/G/B/C, prototypes and full-model decisions."""
    def __init__(self, E, Y, n_protos, seed=0):
        self.E, self.Y = E, Y
        self.protos = F.normalize(torch.tensor(KMeans(max(2, n_protos), n_init=4, random_state=seed)
                                               .fit(E['A'].numpy()).cluster_centers_, dtype=torch.float32), dim=1)
        self.dec = {s: dict(r=nearest(E[s], E['G']), p=nearest(E[s], self.protos)) for s in 'BC'}

    def evaluate(self, emb_fn, gallery_compressed=True, sets='C'):
        """emb_fn(split) -> (n, D) L2-normalised embeddings of the compressed model (CPU float).
        Returns (metrics on C, {split: {'retrieval': 0/1 losses, 'prototype': 0/1 losses}})."""
        EG = emb_fn('G') if gallery_compressed else self.E['G']
        out, loss = {}, {}
        for s in sets:
            Ec = emb_fn(s)
            lr = nearest(Ec, EG) != self.dec[s]['r']
            lp = nearest(Ec, self.protos) != self.dec[s]['p']
            loss[s] = dict(retrieval=lr.numpy().astype(np.int8), prototype=lp.numpy().astype(np.int8))
            if s == 'C':
                out = dict(r_agree=1 - lr.float().mean().item(), p_agree=1 - lp.float().mean().item(),
                           R1=recall_at_1(Ec, self.Y['C']), knn=knn_accuracy(Ec, EG, self.Y['C'], self.Y['G']),
                           drift=(Ec - self.E['C']).norm(dim=1).mean().item())
        return out, loss

    def cert_losses(self, Ec, EG, s, k=5, knn_k=20):
        """0/1 losses of every CERT_TASKS decision for the queries of split s (Ec: compressed embeddings,
        EG: gallery embeddings of the compressed model, or the full ones for a full-model gallery)."""
        if not hasattr(self, '_cf'):
            self._cf, self._ncls = {}, int(self.Y['G'].max()) + 1
        if s not in self._cf:
            E = self.E[s]
            self._cf[s] = dict(top=(E @ self.E['G'].T).topk(k, dim=1).indices, ptop=(E @ self.protos.T).topk(2, dim=1).indices,
                               knn=knn_predict(E, self.E['G'], self.Y['G'], knn_k, self._ncls))
        f = self._cf[s]
        topc = (Ec @ EG.T).topk(k, dim=1).indices
        pc = nearest(Ec, self.protos)
        L = {'retrieval': topc[:, 0] != f['top'][:, 0],
             'retrieval_topk': ~(f['top'] == topc[:, :1]).any(1),
             'recall_topk': ~(topc == f['top'][:, :1]).any(1),
             'prototype': pc != f['ptop'][:, 0],
             'prototype_top2': ~(f['ptop'] == pc[:, None]).any(1),
             'knn': knn_predict(Ec, EG, self.Y['G'], knn_k, self._ncls) != f['knn']}
        return {t: v.numpy().astype(np.int8) for t, v in L.items()}

    def full_metrics(self):
        return self.evaluate(lambda s: self.E[s])[0]
