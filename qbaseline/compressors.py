"""
Compressors that do not follow the PQE structure. Only ZFP, for Section V-G.
PQE pipelines (predictor + entropy coder) are run by experiment.run_pqe().
"""
import numpy as np


class ZFPCompressor:
    """
    zfp in fixed-accuracy mode (absolute tolerance), via zfpy.

    series_length=None: the 1D array as stored. Otherwise reshaped to
    (number of series, series_length), so each 4x4 block covers 4 consecutive time steps
    of 4 neighbouring series.
    """

    def __init__(self, error_bound, series_length=None) -> None:
        self.__error_bound = error_bound
        self.__series_length = series_length

    def get_error_bound(self) -> float:
        return self.__error_bound

    def get_unique_identifier(self) -> str:
        if self.__series_length is None:
            return f"zfp_{self.__error_bound}"
        return f"zfp_2d{self.__series_length}_{self.__error_bound}"

    def compress(self, input_path, output_path) -> None:
        import zfpy  # only needed for this experiment

        data = np.ascontiguousarray(np.load(input_path))

        if self.__series_length is not None:
            if data.ndim != 1 or data.size % self.__series_length != 0:
                raise ValueError(f"cannot reshape {data.shape} into series of length {self.__series_length}")
            data = data.reshape(-1, self.__series_length)

        with open(output_path, "wb") as f:
            f.write(zfpy.compress_numpy(data, tolerance=self.__error_bound))

    def decompress(self, input_path, output_path) -> None:
        import zfpy

        with open(input_path, "rb") as f:
            data = zfpy.decompress_numpy(f.read())

        # back to the 1D layout of the input, so original and reconstruction compare like with like
        with open(output_path, "wb") as f:
            np.save(f, data.reshape(-1))
