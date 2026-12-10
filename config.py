"""
All paths, external programs and parallelism settings in one place.

Every value can be overridden with an environment variable, so nothing in here has to be
edited for a normal run. Relative paths are relative to the repository root.
"""
import os

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))


def _path(environment_variable, default):
    return os.path.abspath(os.path.join(REPO_ROOT, os.environ.get(environment_variable, default)))


# Input data. Expected layout (see README):
#   <DATASETS_ROOT>/raw/ucr_tsca/<Name>/<Name>_TRAIN.tsv, <Name>_TEST.tsv
#   <DATASETS_ROOT>/raw/lfzip/<name>.npy
# data.prepare_datasets() writes cleaned/, normalized/ and normalized_2d/ next to raw/.
DATASETS_ROOT = _path("QB_DATASETS_ROOT", "datasets")

# Compressed files, reconstructions, deltas and statistics. Can be deleted at any time;
# everything in here is recomputed on the next run. Can grow to tens of GB.
CACHE_ROOT = _path("QB_CACHE_ROOT", "cache")

# Small CSVs with all measured values, and the figures made from them.
RESULTS_DIR = _path("QB_RESULTS_DIR", "results")
FIGURES_DIR = _path("QB_FIGURES_DIR", "figures")

# External programs. gzip and zstd are taken from PATH.
BSC_BINARY = _path("QB_BSC", "third_party/libbsc/bsc")
SZ3_BINARY = os.environ.get("QB_SZ3", "sz3")
GNU_TIME = os.environ.get("QB_GNU_TIME", "/usr/bin/time")

MAX_WORKERS = int(os.environ.get("QB_WORKERS", os.cpu_count() or 1))
