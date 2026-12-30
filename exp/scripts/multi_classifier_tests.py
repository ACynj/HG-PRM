#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""multi_classifier_tests.py — Cochran's Q + Friedman/Nemenyi (R2[9])"""
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHODS = ['greedy', 'sc', 'tokbon', 'beam']
TAGS = ['main', 'ord1', 'ord2']


def load(tag):
    recs = [json.loads(l) for l in
            (ROOT / "outputs" / f"results_{tag}.jsonl").read_text().splitlines()]
    return [r for r in recs if "error" not in r]


def chi2_sf(x, df):
    from scipy.stats import chi2
    return float(chi2.sf(x, df))


def main():
    # ---- Cochran's Q, ord0 (main) ----
    main_recs = load('main')
    correct = {m: {} for m in METHODS}
    for r in main_recs:
        if r['method'] in correct:
            correct[r['method']][r['qid']] = 1 if r['correct'] else 0
    qids = sorted(set.intersection(*[set(correct[m]) for m in METHODS]))
    k, N = len(METHODS), len(qids)
    C = [sum(correct[m][q] for q in qids) for m in METHODS]
    colG = [sum(correct[m][q] for m in METHODS) for q in qids]
    sumC = sum(C)
    Q = ((k - 1) * (k * sum(c * c for c in C) - sumC ** 2)
         / (k * sumC - sum(g * g for g in colG)))
    print(f"Cochran's Q (ordering 0, {k} methods, N={N}):")
    for m, c in zip(METHODS, C):
        print(f"  {m:8s} {100*c/N:5.1f}%")
    print(f"  Q={Q:.2f}, df={k-1}, p={chi2_sf(Q, k-1):.3g}")

    # ---- Friedman over 3 orderings, block=(ordering, question) ----
    cells = defaultdict(dict)
    for tag in TAGS:
        for r in load(tag):
            if r['method'] in correct:
                cells[(tag, r['qid'])][r['method']] = 1 if r['correct'] else 0
    ranksum = defaultdict(float)
    nb = 0
    for key, d in cells.items():
        if len(d) < k:
            continue
        order = sorted(METHODS, key=lambda m: -d[m])
        ranks = {}
        i = 0
        while i < k:
            j = i
            while j + 1 < k and d[order[j + 1]] == d[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for t in range(i, j + 1):
                ranks[order[t]] = avg
            i = j + 1
        for m, rk in ranks.items():
            ranksum[m] += rk
        nb += 1
    R = {m: ranksum[m] / nb for m in METHODS}
    chi = nb * 12 / (k * (k + 1)) * sum((R[m] - (k + 1) / 2) ** 2
                                        for m in METHODS)
    print(f"\nFriedman (block=ordering×question, n={nb}):")
    print(f"  chi2={chi:.2f}, df={k-1}, p={chi2_sf(chi, k-1):.3g}")
    print(f"  mean ranks: {{{', '.join(f'{m}: {R[m]:.2f}' for m in METHODS)}}}")
    q_alpha = 2.569  # Nemenyi, alpha=.05, k=4
    CD = q_alpha * math.sqrt(k * (k + 1) / (6 * nb))
    print(f"  Nemenyi CD(0.05)={CD:.3f}; beam-vs-greedy gap="
          f"{R['greedy'] - R['beam']:.2f}")

    # ---- Holm-corrected pairwise McNemar (ord0), deployable methods ----
    def mcnemar(m1, m2):
        b = sum(1 for q in qids if correct[m1][q] and not correct[m2][q])
        c = sum(1 for q in qids if not correct[m1][q] and correct[m2][q])
        n2 = b + c
        if n2 == 0:
            return 1.0, b, c
        p = 2 * sum(math.comb(n2, i) for i in range(min(b, c) + 1)) / 2 ** n2
        return min(1.0, p), b, c

    pairs = []
    for i in range(len(METHODS)):
        for j in range(i + 1, len(METHODS)):
            p, b, c = mcnemar(METHODS[i], METHODS[j])
            pairs.append((METHODS[i], METHODS[j], p, b, c))
    pairs.sort(key=lambda x: x[2])
    mtests = len(pairs)
    print(f"\nPairwise McNemar + Holm (ordering 0, {mtests} tests):")
    for rank, (m1, m2, p, b, c) in enumerate(pairs):
        holm = min(1.0, p * (mtests - rank))
        print(f"  {m1:8s} vs {m2:8s}: p={p:.3g}  Holm={holm:.3g}  "
              f"(+{b}/-{c})")


if __name__ == "__main__":
    main()
