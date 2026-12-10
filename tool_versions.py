"""
Versions of all external programs and Python packages this repository uses.

    python tool_versions.py
        prints the versions currently installed (and, on Arch-based systems, their
        install/upgrade history from /var/log/pacman.log)

    python tool_versions.py --verify-cache <dir>
        additionally re-encodes cached deltas files in <dir> with the current gzip, zstd and
        BSC and compares the result byte by byte with the cached compressed files. Identical
        output means the current programs are equivalent to the ones that produced the cache.
        <dir> is a directory with files <name>_<predictor>_<bound>_deltas.npy and
        <name>_<predictor>_e<bound>_<coder>, e.g. cache/pqe/normalized/ucr_tsca or the old
        quantization_results/normalized/ucr_tsca.
"""
import argparse
import glob
import importlib.metadata
import os
import platform
import shutil
import subprocess
import sys
import tempfile

import config

PYTHON_PACKAGES = ["numpy", "pandas", "scipy", "matplotlib", "seaborn", "padasip", "zfpy"]
PACMAN_PACKAGES = ["gzip", "zstd", "python", "python-numpy", "python-pandas", "python-scipy", "time"]


def first_output_line(command, contains=None):
    """First line of the program's output (stdout or stderr), optionally the first one containing `contains`."""
    if shutil.which(command[0]) is None:
        return "not found"
    result = subprocess.run(command, capture_output=True, text=True)
    lines = [line.strip() for line in (result.stdout + result.stderr).splitlines() if line.strip()]
    if contains is not None:
        matching = [line for line in lines if contains in line]
        return matching[0] if matching else "(version not reported)"
    return lines[0] if lines else "(no output)"


def print_versions():
    print(f"platform        {platform.platform()}")
    print(f"python          {sys.version.split()[0]}")
    for package in PYTHON_PACKAGES:
        try:
            version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            version = "not installed"
        print(f"{package:15s} {version}")

    print(f"bsc             {first_output_line([config.BSC_BINARY], contains='Version')}  ({config.BSC_BINARY})")
    print(f"gzip            {first_output_line(['gzip', '--version'])}  ({shutil.which('gzip')})")
    print(f"zstd            {first_output_line(['zstd', '--version'])}  ({shutil.which('zstd')})")
    # sz3 -v exists since 3.3; older releases print their usage text instead (no version)
    print(f"sz3             {first_output_line([config.SZ3_BINARY, '-v'], contains='Version')}  ({shutil.which(config.SZ3_BINARY)})")
    print(f"GNU time        {first_output_line([config.GNU_TIME, '--version'])}")


def print_pacman_history():
    log_path = "/var/log/pacman.log"
    if not os.path.exists(log_path):
        return
    print(f"\ninstall/upgrade history from {log_path}:")
    with open(log_path, errors="replace") as f:
        for line in f:
            parts = line.split()
            # [2026-05-01T12:00:00+0200] [ALPM] upgraded zstd (1.5.6-1 -> 1.5.7-1)
            if len(parts) >= 4 and parts[2] in ("installed", "upgraded", "downgraded") and parts[3] in PACMAN_PACKAGES:
                print("  " + line.rstrip())


def verify_cache(cache_dir, limit_per_coder=20):
    """Re-encode cached deltas with the current coders and compare with the cached compressed files."""
    from qbaseline.entropy_coders import BSC, GZip, Zstd

    print(f"\nre-encoding cached deltas in {cache_dir}:")
    for coder in [GZip(), Zstd(), BSC()]:
        coder_id = coder.get_unique_identifier()
        identical, different, checked = 0, [], 0

        for compressed_path in sorted(glob.glob(os.path.join(cache_dir, f"*_e*_{coder_id}"))):
            # <name>_<predictor>_e<bound>_<coder>  ->  <name>_<predictor>_<bound>_deltas.npy
            stem = compressed_path[:-len(f"_{coder_id}")]
            head, bound = stem.rsplit("_e", 1)
            deltas_path = f"{head}_{bound}_deltas.npy"
            if not os.path.exists(deltas_path):
                continue

            with tempfile.TemporaryDirectory() as work_dir:
                output_path = os.path.join(work_dir, "out")
                coder.encode(deltas_path, output_path)
                same = open(output_path, "rb").read() == open(compressed_path, "rb").read()

            checked += 1
            if same:
                identical += 1
            else:
                different.append((os.path.basename(compressed_path), os.path.getsize(compressed_path), os.path.getsize(output_path)))
            if checked >= limit_per_coder:
                break

        print(f"  {coder_id:5s}: {identical} of {checked} identical")
        for name, cached_size, new_size in different[:5]:
            print(f"         differs: {name} (cached {cached_size} bytes, now {new_size} bytes)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-cache", metavar="DIR", help="re-encode cached deltas in DIR and compare")
    args = parser.parse_args()

    print_versions()
    print_pacman_history()
    if args.verify_cache:
        verify_cache(args.verify_cache)


if __name__ == "__main__":
    main()