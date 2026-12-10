"""
Dataset preparation (Section V-A).

    <DATASETS_ROOT>/raw/<collection>/...          as downloaded (synthetic: generated here)
    <DATASETS_ROOT>/cleaned/<collection>/X.npy    float32, 1D, values as given
    <DATASETS_ROOT>/normalized/<collection>/X.npy float32, 1D, every series z-normalized
    <DATASETS_ROOT>/normalized_2d/ucr_tsca/X.npy  same values as normalized/, one row per series

Existing outputs are kept, so preparation only does work on the first run.
"""
import os

import numpy as np
from scipy.stats import zscore

import config
from qbaseline.synthetic import write_synthetic_datasets

COLLECTIONS = ["ucr_tsca", "lfzip", "synthetic_datasets"]


def collection_dir(stage, collection):
    return os.path.join(config.DATASETS_ROOT, stage, collection)


def dataset_path(stage, dataset):
    """dataset is '<collection>/<name>.npy', as used in all result tables."""
    return os.path.join(config.DATASETS_ROOT, stage, dataset)


# ---------------------------------------------------------------------------
# Reading the raw formats
# ---------------------------------------------------------------------------

def read_ucr_tsca(raw_dataset_dir):
    """UCR 2018 archive: <Name>_TEST.tsv and <Name>_TRAIN.tsv, one series per line, label first. Test first."""
    name = os.path.basename(raw_dataset_dir)
    data_test = np.genfromtxt(os.path.join(raw_dataset_dir, f"{name}_TEST.tsv"), dtype=np.float32)[:, 1:]
    data_train = np.genfromtxt(os.path.join(raw_dataset_dir, f"{name}_TRAIN.tsv"), dtype=np.float32)[:, 1:]
    return np.concatenate([data_test, data_train])


def read_npy(raw_dataset_path):
    return np.load(raw_dataset_path)


READERS = {"ucr_tsca": read_ucr_tsca, "lfzip": read_npy, "synthetic_datasets": read_npy}


# ---------------------------------------------------------------------------
# Preparation
# ---------------------------------------------------------------------------

def normalize_rows(data):
    """z-normalize every series (row) individually. A 1D array is one series."""
    if data.ndim == 1:
        data = data.reshape(1, -1)
    return zscore(data, axis=1).astype(data.dtype)


def prepare_collection(collection):
    raw_root = collection_dir("raw", collection)
    if not os.path.isdir(raw_root):
        print(f"[data] {raw_root} not found, skipping collection {collection}")
        return

    cleaned_root = collection_dir("cleaned", collection)
    normalized_root = collection_dir("normalized", collection)
    os.makedirs(cleaned_root, exist_ok=True)
    os.makedirs(normalized_root, exist_ok=True)

    for raw_name in sorted(os.listdir(raw_root)):
        name, _ = os.path.splitext(raw_name)
        cleaned_path = os.path.join(cleaned_root, f"{name}.npy")
        normalized_path = os.path.join(normalized_root, f"{name}.npy")
        if os.path.exists(cleaned_path) and os.path.exists(normalized_path):
            continue

        print(f"[data] preparing {collection}/{name}")
        cleaned = READERS[collection](os.path.join(raw_root, raw_name))
        np.save(cleaned_path, cleaned.reshape(-1))
        np.save(normalized_path, normalize_rows(cleaned).reshape(-1))


def prepare_ucr_2d():
    """One row per series, for the concatenation experiment (Appendix A) and 2D ZFP."""
    raw_root = collection_dir("raw", "ucr_tsca")
    if not os.path.isdir(raw_root):
        return

    output_root = collection_dir("normalized_2d", "ucr_tsca")
    os.makedirs(output_root, exist_ok=True)

    for name in sorted(os.listdir(raw_root)):
        output_path = os.path.join(output_root, f"{name}.npy")
        if os.path.exists(output_path):
            continue

        normalized = normalize_rows(read_ucr_tsca(os.path.join(raw_root, name)))

        flat = np.load(os.path.join(collection_dir("normalized", "ucr_tsca"), f"{name}.npy"))
        if not np.array_equal(normalized.reshape(-1), flat, equal_nan=True):
            raise RuntimeError(f"2D version of {name} differs from the 1D normalized version")

        np.save(output_path, normalized)


def prepare_datasets():
    synthetic_root = collection_dir("raw", "synthetic_datasets")
    if not os.path.isdir(synthetic_root):
        write_synthetic_datasets(synthetic_root)

    for collection in COLLECTIONS:
        prepare_collection(collection)
    prepare_ucr_2d()


# ---------------------------------------------------------------------------
# Listing
# ---------------------------------------------------------------------------

def list_datasets(collection, stage="normalized"):
    """
    '<collection>/<name>.npy' for every prepared dataset without NaN/inf values. The quantizer
    silently maps NaN/inf to INT32_MIN, which corrupts all results on such a dataset, so they
    are skipped (and reported).
    """
    root = collection_dir(stage, collection)
    if not os.path.isdir(root):
        return []

    datasets = []
    for file_name in sorted(os.listdir(root)):
        data = np.load(os.path.join(root, file_name), mmap_mode="r")
        if not np.isfinite(data).all():
            print(f"[data] SKIPPING {collection}/{file_name}: {np.count_nonzero(~np.isfinite(data))} NaN/inf values")
            continue
        datasets.append(f"{collection}/{file_name}")
    return datasets
