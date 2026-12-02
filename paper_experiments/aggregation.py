"""An explicitly non-official FedTGD-inspired logit-only comparison.
Paper abstract (ICDCS 2024, DOI 10.1109/ICDCS60910.2024.00086) specifies DBSCAN
and maximum cosine similarity of top-k logits; detailed original algorithm and
hyperparameters were not accessible. Do NOT report this as exact FedTGD.
"""
from __future__ import annotations
import os, math
import torch

def dbscan_components(distance, eps, min_samples):
    """Deterministic DBSCAN on a small precomputed distance matrix (includes self)."""
    n = len(distance)
    neighbors = [[j for j in range(n) if float(distance[i,j]) <= eps] for i in range(n)]
    core = [len(x)>=min_samples for x in neighbors]
    labels = [-1]*n
    group = 0
    for i in range(n):
        if labels[i] != -1 or not core[i]: continue
        labels[i] = group; stack = [i]
        while stack:
            u=stack.pop()
            for j in neighbors[u]:
                if labels[j] == -1:
                    labels[j] = group
                    if core[j]: stack.append(j)
        group += 1
    return labels

@torch.no_grad()
def fedtgd_inspired_probabilities(logits, *, temperature):
    if not logits or temperature <= 0: raise ValueError('Empty logits or invalid temperature')
    z = torch.stack([x.detach().cpu().float() for x in logits])
    if z.ndim != 3 or not torch.isfinite(z).all(): raise ValueError('Expected finite [K,P,C]')
    n,p,c = z.shape
    k = int(os.environ.get('PAPER_TGD_TOPK','3'))
    eps=float(os.environ.get('PAPER_TGD_EPS','0.25'))
    min_samples=int(os.environ.get('PAPER_TGD_MIN_SAMPLES','3'))
    if not 1<=k<=c or not 0<eps<=2 or min_samples<1: raise ValueError('Invalid approximate TGD parameters')
    z = z-z.mean(dim=-1,keepdim=True)  # prediction-gauge invariance
    vals, inds = z.topk(k,dim=-1)
    sparse = torch.zeros_like(z).scatter(-1,inds,vals)
    features=sparse.flatten(1)
    normalized=torch.nn.functional.normalize(features,dim=1,eps=1e-12)
    sim=(normalized@normalized.T).clamp(-1,1)
    # Identical all-zero rows are identical, not outliers.
    zeros=features.norm(dim=1)<=1e-12
    sim[zeros[:,None]&zeros[None,:]]=1
    distance=(1-sim).clamp(0,2);distance.fill_diagonal_(0)
    labels=dbscan_components(distance,eps,min_samples)
    clusters=[[i for i,l in enumerate(labels) if l==g] for g in sorted(set(labels)-{-1})]
    # Largest cluster, then maximum average intra-cluster cosine similarity.
    if clusters:
        ids=max(clusters,key=lambda ids:(len(ids),float(sim[ids][:,ids].mean()),-min(ids)))
    else:
        # Explicit fallback: most central teacher (not an oracle).
        ids=[int(sim.mean(dim=1).argmax())]
    q=torch.softmax(z[ids]/float(temperature),dim=-1).mean(0)
    if not torch.isfinite(q).all(): raise ValueError('Nonfinite aggregate')
    return q/q.sum(-1,keepdim=True)
