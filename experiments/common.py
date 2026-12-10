import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

import config
from qbaseline.predictors import NLMSPredictor, SimpleLorenzoPredictor, ZeroPredictor
from qbaseline.quantizers import LinearQuantizer

ERROR_BOUNDS = [1e-5, 1e-3, 1e-1]


def make_quantizer(error_bound):
    return LinearQuantizer(np.float32().dtype, np.int32().dtype, error_bound)


def all_predictors(error_bound):
    """Zero (direct quantization), Lorenzo and NLMS-32, in the order used in all figures."""
    quantizer = make_quantizer(error_bound)
    return [ZeroPredictor(quantizer), SimpleLorenzoPredictor(quantizer), NLMSPredictor(quantizer)]


def run_tasks(tasks):
    """
    tasks: list of (label, function, args); every function returns a list of rows (dicts).
    Runs them in parallel and returns (all rows, number of failed tasks). A failed task is
    reported with its traceback and does not stop the others.
    """
    if not os.path.exists(config.BSC_BINARY):
        sys.exit(f"BSC not found at {config.BSC_BINARY}; build it with 'make -C third_party/libbsc' or set QB_BSC")

    rows, failed = [], 0
    start = time.time()
    print(f"running {len(tasks)} tasks on {config.MAX_WORKERS} workers", flush=True)

    with ProcessPoolExecutor(max_workers=config.MAX_WORKERS) as executor:
        futures = {executor.submit(function, *args): label for label, function, args in tasks}
        for finished, future in enumerate(as_completed(futures), start=1):
            try:
                rows.extend(future.result())
            except Exception:
                failed += 1
                print(f"FAILED: {futures[future]}\n{traceback.format_exc()}", file=sys.stderr, flush=True)
            if finished % 10 == 0 or finished == len(tasks):
                print(f"[{finished}/{len(tasks)} tasks, {(time.time() - start) / 60:.1f} min]", flush=True)

    return rows, failed


def save_results(rows, file_name, sort_by):
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    path = os.path.join(config.RESULTS_DIR, file_name)
    pd.DataFrame(rows).sort_values(sort_by).to_csv(path, index=False)
    print(f"wrote {len(rows)} rows to {path}")


def finish(failed):
    if failed:
        sys.exit(f"{failed} task(s) failed, see above. Rerunning continues from the cache.")


def dataset_size(dataset, stage="normalized"):
    """Number of values, for scheduling the largest tasks first."""
    return np.load(os.path.join(config.DATASETS_ROOT, stage, dataset), mmap_mode="r").size