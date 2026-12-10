from abc import ABC, abstractmethod

import numpy as np


class Quantizer(ABC):

    def __init__(self, original_dtype: np.dtype, quantized_dtype: np.dtype, error_bound: float) -> None:
        self._original_dtype = original_dtype
        self._quantized_dtype = quantized_dtype
        self._error_bound = error_bound

    def get_error_bound(self):
        return self._error_bound

    def quantize(self, original_array: np.ndarray) -> np.ndarray:
        return self._quantize(original_array).astype(self._quantized_dtype, casting="safe")

    def unquantize(self, quantized_array: np.ndarray) -> np.ndarray:
        return self._unquantize(quantized_array).astype(self._original_dtype, casting="safe")

    def quantize_single_value(self, x):
        return self._quantize(x).astype(self._quantized_dtype, casting="safe")

    def unquantize_single_value(self, x):
        return self._unquantize(x).astype(self._original_dtype, casting="safe")

    @abstractmethod
    def _quantize(self, original_array: np.ndarray) -> np.ndarray:
        pass

    @abstractmethod
    def _unquantize(self, quantized_array: np.ndarray) -> np.ndarray:
        pass


class LinearQuantizer(Quantizer):
    """
    Uniform mid-tread quantizer. The bin width is 1.98 * error_bound rather than 2 * error_bound,
    a 1% safety margin against rounding in the float32 reconstruction.

    The arithmetic runs in np.longdouble. On x86-64 Linux that is the same 80-bit extended
    type the original code got from np.float128 (np.float128 is an alias of it there);
    np.float128 does not exist on Windows or Apple Silicon, np.longdouble does.
    """

    def __init__(self, original_dtype: np.dtype, quantized_dtype: np.dtype, error_bound: float) -> None:
        super().__init__(original_dtype, quantized_dtype, error_bound)

        self.__bin_width = 1.98 * error_bound

    def _quantize(self, original_array: np.ndarray) -> np.ndarray:
        return ((np.asarray(original_array).astype(np.longdouble, casting="safe") + (0.5 * self.__bin_width))
                // self.__bin_width).astype(self._quantized_dtype, casting="unsafe")

    def _unquantize(self, quantized_array: np.ndarray) -> np.ndarray:
        return (np.asarray(quantized_array).astype(np.longdouble, casting="safe")
                * self.__bin_width).astype(self._original_dtype, casting="unsafe")
