"""Minimal source clustering for Echo Chamber analysis.

Algorithm (simplified as requested):
1) Build text for each item: repeated domain tokens + title + snippet/content
2) Vectorize with TF-IDF (1-2 grams)
3) KMeans clustering (k=min(n, n_clusters), and >=2 when n>=2)
4) Assign labels: cluster_0 ... cluster_{k-1}

If scikit-learn is unavailable, fall back to a single cluster.
"""

from __future__ import annotations
from typing import List, Dict, Any, Tuple
from urllib.parse import urlparse
import re
from typing import Optional


def extract_domain(url: str) -> str:
    try:
        return urlparse(url).netloc.lower()
    except Exception:
        return "unknown"


def rule_based_assign(sources: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Enrich with domain; categorization is handled by KMeans clustering."""
    enriched = []
    for s in sources:
        domain = extract_domain(s.get("url", ""))
        enriched.append({**s, "domain": domain, "category": "unknown"})
    return enriched


def optional_cluster(sources: List[Dict[str, Any]], n_clusters: int = 5) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Cluster sources with TF-IDF + KMeans using domain+title+snippet.

    This simplified version avoids embeddings and complex fallbacks.
    """
    # Prepare texts with domain weighting
    def _domain_tokens(domain: str) -> List[str]:
        if not domain:
            return []
        parts = re.split(r"[\.-]", domain.lower())
        return [p for p in parts if p]

    texts: List[str] = []
    for s in sources:
        dom = s.get("domain") or extract_domain(s.get("url", ""))
        dom_toks = _domain_tokens(dom)
        dom_boost = " ".join(dom_toks * 5)
        title = s.get("title") or ""
        snippet = (s.get("text") or s.get("snippet") or "")
        texts.append(f"{dom_boost} {title} {snippet}")

    n = len(sources)
    if n <= 1:
        for s in sources:
            s["cluster_label"] = 0
            s["category"] = "cluster_0"
        return sources, {"clustering": "single-item"}

    k = max(2, min(n_clusters, n))

    # TF-IDF + KMeans (character n-grams to better handle Chinese)
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.cluster import KMeans

        vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 4),
            max_features=20000,
            sublinear_tf=True,
        )
        X = vectorizer.fit_transform(texts)
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X)
        # Try a second seed if degenerate
        if len(set(labels)) < 2 and k >= 2:
            km = KMeans(n_clusters=k, n_init=10, random_state=7)
            labels = km.fit_predict(X)
        for s, label in zip(sources, labels):
            s["cluster_label"] = int(label)
            s["category"] = f"cluster_{label}"
        return sources, {"clustering": f"char-tfidf+kmeans k={k}"}
    except Exception:
        # Fallback: minimal in-house char-gram KMeans (cosine) to produce >=2 groups when possible
        try:
            labels = _fallback_char_kmeans(texts, k)
            # If still degenerate, even-odd split as the last resort
            if len(set(labels)) < 2 and n >= 2:
                labels = [i % 2 for i in range(n)]
            for s, label in zip(sources, labels):
                s["cluster_label"] = int(label)
                s["category"] = f"cluster_{label}"
            return sources, {"clustering": f"fallback char-kmeans k={k}"}
        except Exception:
            for s in sources:
                s["cluster_label"] = 0
                s["category"] = "cluster_0"
            return sources, {"clustering": "clustering unavailable; fallback single cluster"}


def _fallback_char_kmeans(texts: List[str], k: int, max_features: int = 8000, ngram_range: Tuple[int, int] = (2, 4), iters: int = 12, seed: int = 42) -> List[int]:
    """Very small KMeans with char n-gram TF vectors and cosine distance.

    Designed as a dependency-free fallback (no sklearn). Not optimized, but OK for small N.
    Returns labels list of length len(texts).
    """
    import math
    from collections import Counter

    def char_ngrams(s: str, nmin: int, nmax: int) -> Counter:
        s = (s or "").strip()
        grams = []
        for n in range(nmin, nmax + 1):
            grams.extend([s[i:i+n] for i in range(0, max(0, len(s) - n + 1))])
        return Counter(grams)

    # Build vocabulary by global freq
    docs = [char_ngrams(t, ngram_range[0], ngram_range[1]) for t in texts]
    global_freq = Counter()
    for c in docs:
        global_freq.update(c)
    vocab = {g for g, _ in global_freq.most_common(max_features)}
    vocab_index = {g: idx for idx, g in enumerate(vocab)}

    # Build dense, L2-normalized vectors
    dim = len(vocab_index)
    vecs: List[List[float]] = []
    for c in docs:
        v = [0.0] * dim
        total = 0.0
        for g, cnt in c.items():
            idx = vocab_index.get(g)
            if idx is not None:
                v[idx] = float(cnt)
                total += v[idx] * v[idx]
        norm = math.sqrt(total) or 1.0
        v = [x / norm for x in v]
        vecs.append(v)

    n = len(vecs)
    if n == 0:
        return []
    if k <= 1 or n == 1:
        return [0] * n
    k = min(k, n)

    # kmeans++ init (cosine distance = 1 - dot)
    import random
    rnd = random.Random(seed)
    centers = [vecs[rnd.randrange(n)]]
    while len(centers) < k:
        # compute distance to nearest center
        dists = []
        for v in vecs:
            best = 1.0
            for c in centers:
                # cosine distance
                dot = sum(a*b for a, b in zip(v, c))
                d = 1.0 - dot
                if d < best:
                    best = d
            dists.append(best)
        # choose new center weighted by distance^2
        total = sum(d*d for d in dists) or 1.0
        pick = rnd.random() * total
        acc = 0.0
        chosen = 0
        for i, d in enumerate(dists):
            acc += d*d
            if acc >= pick:
                chosen = i
                break
        centers.append(vecs[chosen])

    labels = [0] * n
    for _ in range(iters):
        # assign
        changed = False
        for i, v in enumerate(vecs):
            best_c = 0
            best_d = 1e9
            for ci, c in enumerate(centers):
                dot = sum(a*b for a, b in zip(v, c))
                d = 1.0 - dot
                if d < best_d:
                    best_d = d
                    best_c = ci
            if labels[i] != best_c:
                labels[i] = best_c
                changed = True
        # update
        new_centers = [[0.0]*dim for _ in range(k)]
        counts = [0]*k
        for v, lab in zip(vecs, labels):
            counts[lab] += 1
            for j, val in enumerate(v):
                new_centers[lab][j] += val
        for ci in range(k):
            if counts[ci] > 0:
                inv = 1.0 / counts[ci]
                # L2 normalize
                norm = math.sqrt(sum((inv*x)*(inv*x) for x in new_centers[ci])) or 1.0
                centers[ci] = [(inv*x)/norm for x in new_centers[ci]]
        if not changed:
            break

    return labels

 
