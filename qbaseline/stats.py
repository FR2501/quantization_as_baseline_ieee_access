"""
Compressibility measures of the deltas (Section III-B): symbol-wise entropies, contextual
(conditional) entropies and average run length, all on the raw bytes or 32-bit words.

Same definitions as the original stats.py; the entropies are computed with np.unique
instead of Python Counters, which gives the same values (up to floating-point summation
order) and is much faster on the large datasets.
"""
import numpy as np


def shannon_entropy(symbols: np.ndarray) -> float:
    _, counts = np.unique(symbols, return_counts=True)
    probs = counts / counts.sum()
    return float(-np.sum(probs * np.log2(probs + 1e-12)))  # the 1e-12 is from the original code


def run_length_stats(a: np.ndarray):
    """Mean run length, max run length and run-length histogram of a 1D uint8 array."""
    assert a.dtype == np.uint8 and a.ndim == 1

    change_points = np.nonzero(np.diff(a) != 0)[0] + 1
    boundaries = np.concatenate(([0], change_points, [len(a)]))
    run_lengths = np.diff(boundaries)

    unique, counts = np.unique(run_lengths, return_counts=True)
    return run_lengths.mean(), run_lengths.max(), dict(zip(unique.tolist(), counts.tolist()))


def context_entropy(a: np.ndarray, order: int = 1) -> float:
    """
    Conditional entropy H(X_t | X_{t-1}, ..., X_{t-order}) of a 1D uint8 array, in bits per
    symbol, estimated from the empirical joint frequencies:

        H = - sum_{c, x} p(c, x) * log2 p(x | c),   p(x | c) = n(c, x) / n(c)
    """
    assert a.dtype == np.uint8 and a.ndim == 1
    assert 0 <= order <= 7

    n = len(a)
    if n <= order:
        return 0.0

    if order == 0:
        counts = np.bincount(a, minlength=256)
        probs = counts[counts > 0] / n
        return float(-np.sum(probs * np.log2(probs)))

    # Pack each context (the `order` preceding bytes) and the following byte into one integer.
    n_pairs = n - order
    context = np.zeros(n_pairs, dtype=np.uint64)
    for offset in range(order):
        context = (context << np.uint64(8)) | a[offset:offset + n_pairs].astype(np.uint64)
    pair = (context << np.uint64(8)) | a[order:].astype(np.uint64)

    # n(c, x) for every observed pair, and n(c) for the context of every observed pair
    unique_pairs, pair_counts = np.unique(pair, return_counts=True)
    _, context_index = np.unique(unique_pairs >> np.uint64(8), return_inverse=True)
    context_counts = np.bincount(context_index, weights=pair_counts)

    return float(-np.sum(pair_counts / n_pairs * np.log2(pair_counts / context_counts[context_index])))


def stat_report(deltas: np.ndarray) -> dict:
    """All measures used in the paper, for one deltas array."""
    deltas = np.ascontiguousarray(deltas.reshape(-1))
    as_bytes = deltas.view(np.uint8)

    return {
        "int_entropy": shannon_entropy(deltas.view(np.uint32)),
        "entropy": shannon_entropy(as_bytes),
        "cont_entr_1": context_entropy(as_bytes, 1),
        "cont_entr_2": context_entropy(as_bytes, 2),
        "cont_entr_4": context_entropy(as_bytes, 4),
        "avg_rl": run_length_stats(as_bytes)[0],
    }
