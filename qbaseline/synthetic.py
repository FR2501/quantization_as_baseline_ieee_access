"""
Synthetic signal classes of Section V-F. Same generators and parameters as the original
synth_datasets.py, but without side effects on import: the random generator is passed in.

The datasets and the example series in Fig. 10 come from one generator seeded with 42: first
all datasets are drawn (in the order below), then the examples, as in the original code.
"""
import os

import numpy as np

SEED = 42


def generate_step(rng, n, dwell_mean, noise_std, n_levels=2):
    levels = np.linspace(-1, 1, n_levels)
    signal = np.zeros(n)
    i = 0
    current_level = rng.choice(levels)
    while i < n:
        dwell = max(1, int(rng.geometric(1/dwell_mean)))
        signal[i:i+dwell] = current_level
        i += dwell
        current_level = rng.choice([l for l in levels if l != current_level])
    return signal + rng.normal(0, noise_std, n)


def generate_piecewise_linear(rng, n, segment_length_mean, noise_std):
    signal = np.zeros(n)
    i = 0
    current_value = rng.uniform(-1, 1)
    while i < n:
        length = max(2, int(rng.geometric(1/segment_length_mean)))
        target = rng.uniform(-1, 1)
        segment = np.linspace(current_value, target, min(length, n-i))
        signal[i:i+len(segment)] = segment
        current_value = target
        i += len(segment)
    return signal + rng.normal(0, noise_std, n)


def generate_sinusoidal(rng, n, frequency, noise_std):
    t = np.arange(n)
    signal = np.sin(2 * np.pi * frequency * t)
    return signal + rng.normal(0, noise_std, n)


def generate_ar(rng, n, ar_coef, noise_std):
    # AR(1); ar_coef controls the temporal dependence
    signal = np.zeros(n)
    signal[0] = rng.normal(0, noise_std)
    for i in range(1, n):
        signal[i] = ar_coef * signal[i-1] + rng.normal(0, noise_std)
    return signal


def generate_synthetic_datasets(rng, n=1000, n_instances=50):
    """All classes and parameters. Every dataset is n_instances series of length n, concatenated."""
    datasets = {}

    for dwell in [1, 2, 4, 8, 16, 32, 64]:
        for noise in [0.0, 0.01, 0.1, 1.0]:
            datasets[f'step_dwell{dwell}_noise{noise}'] = np.concatenate(
                [generate_step(rng, n, dwell, noise) for _ in range(n_instances)]).astype(np.float32)

    for seg_len in [2, 4, 8, 16, 32, 64, 128]:
        for noise in [0.0, 0.01, 0.1, 1.0]:
            datasets[f'linear_seg{seg_len}_noise{noise}'] = np.concatenate(
                [generate_piecewise_linear(rng, n, seg_len, noise) for _ in range(n_instances)]).astype(np.float32)

    for freq in [0.001, 0.005, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0]:
        for noise in [0.0, 0.01, 0.1, 1.0]:
            datasets[f'sine_freq{freq}_noise{noise}'] = np.concatenate(
                [generate_sinusoidal(rng, n, freq, noise) for _ in range(n_instances)]).astype(np.float32)

    for ar_coef in [0.0, 0.5, 0.8, 0.9, 0.95, 0.99, 0.999]:
        for noise in [0.0, 0.01, 0.1, 1.0]:
            datasets[f'ar_coef{ar_coef}_noise{noise}'] = np.concatenate(
                [generate_ar(rng, n, ar_coef, noise) for _ in range(n_instances)]).astype(np.float32)

    return datasets


def write_synthetic_datasets(output_dir):
    os.makedirs(output_dir, exist_ok=True)
    datasets = generate_synthetic_datasets(np.random.default_rng(SEED))
    for name, data in datasets.items():
        np.save(os.path.join(output_dir, f"{name}.npy"), data)
    print(f"Wrote {len(datasets)} synthetic datasets to {output_dir}")


def example_series(n=500):
    """The four series shown in Fig. 10."""
    rng = np.random.default_rng(SEED)
    generate_synthetic_datasets(rng)  # advance the generator exactly as in the original run
    return {
        'Step function\n(dwell=16, noise=0.1)': generate_step(rng, n, 16, 0.1),
        'Piecewise linear\n(seg=64, noise=0.1)': generate_piecewise_linear(rng, n, 64, 0.1),
        'Sinusoidal\n(freq=0.02, noise=0.1)': generate_sinusoidal(rng, n, 0.02, 0.1),
        'AR process\n(coef=0.95, noise=0.1)': generate_ar(rng, n, 0.95, 0.1),
    }
