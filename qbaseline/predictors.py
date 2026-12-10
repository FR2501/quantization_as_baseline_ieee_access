"""
Predictors of the PQE framework (Section IV-B of the paper).

predict() turns a float32 array into quantized integer residuals ("deltas"), reconstruct()
inverts that. Both work on .npy files, so every intermediate result can be cached on disk.
"""
from abc import ABC, abstractmethod

import numpy as np
from padasip.filters import FilterNLMS

from qbaseline.quantizers import Quantizer


class Predictor(ABC):

    def __init__(self, quantizer: Quantizer):
        self._quantizer = quantizer

    def predict(self, input_path, output_path):
        deltas = self._predict(np.load(input_path)).astype(self._quantizer._quantized_dtype, casting="safe")
        with open(output_path, "wb") as f:
            np.save(f, deltas)

    def reconstruct(self, input_path, output_path):
        reconstruction = self._reconstruct(np.load(input_path)).astype(self._quantizer._original_dtype, casting="safe")
        with open(output_path, "wb") as f:
            np.save(f, reconstruction)

    def get_error_bound(self):
        return self._quantizer.get_error_bound()

    @abstractmethod
    def get_unique_identifier(self) -> str:
        pass

    @abstractmethod
    def _predict(self, input_data: np.ndarray) -> np.ndarray:
        pass

    @abstractmethod
    def _reconstruct(self, deltas: np.ndarray) -> np.ndarray:
        pass


class ZeroPredictor(Predictor):
    """
    Direct quantization: the prediction is always 0, so the deltas are the quantized input.
    Vectorized; gives the same values as quantizing value by value.
    """

    def get_unique_identifier(self):
        return "quant"

    def _predict(self, input_data):
        return self._quantizer.quantize(input_data)

    def _reconstruct(self, deltas):
        return self._quantizer.unquantize(deltas)


class SimpleLorenzoPredictor(Predictor):
    """Univariate Lorenzo: predicts the previous reconstructed value (delta encoding)."""

    def get_unique_identifier(self) -> str:
        return "lorenzo"

    def _predict(self, input_data):
        orig_shape = input_data.shape
        input_data = input_data.reshape(-1)

        deltas = np.zeros(input_data.shape, dtype=self._quantizer._quantized_dtype)
        reconstruction = np.zeros(input_data.shape, dtype=input_data.dtype)

        deltas[0] = self._quantizer.quantize_single_value(input_data[0])
        reconstruction[0] = self._quantizer.unquantize_single_value(deltas[0])

        for i in range(1, len(input_data)):
            prediction = reconstruction[i-1]
            deltas[i] = self._quantizer.quantize_single_value(input_data[i] - prediction)
            reconstruction[i] = prediction + self._quantizer.unquantize_single_value(deltas[i])

        return deltas.reshape(orig_shape)

    def _reconstruct(self, deltas):
        orig_shape = deltas.shape
        deltas = deltas.reshape(-1)

        reconstruction = np.zeros(deltas.shape, dtype=self._quantizer._original_dtype)
        reconstruction[0] = self._quantizer.unquantize_single_value(deltas[0])

        for i in range(1, len(reconstruction)):
            prediction = reconstruction[i-1]
            reconstruction[i] = prediction + self._quantizer.unquantize_single_value(deltas[i])

        return reconstruction.reshape(orig_shape)


class NLMSPredictor(Predictor):
    """
    NLMS of order window_size with LFZip's default hyperparameters.

    At step i, the filter first adapts to the last known value, rec[i-1], using the window that
    preceded it, then predicts x[i] from the window_size most recent values rec[i-w .. i-1].
    This matches the formula in Section IV-B and LFZip's nlms_compress.py.

    The first window_size + 1 values (of the stream, or of every series with reset_after_each)
    are quantized directly.

    reset_after_each=True expects a 2D input with one series per row and restarts the filter
    at the beginning of every row. Otherwise the input is flattened and treated as one stream.

    FIXED compared to the code behind the camera-ready version:
      - prediction used rec[i-w-1 .. i-2] instead of rec[i-w .. i-1], i.e. lagged by one step,
      - series boundaries for the reset were taken from the number of rows (orig_shape[0])
        instead of the series length (orig_shape[-1]), for both variants.
    """

    def __init__(self, quantizer, window_size=32, mu=0.5, eps=0.01, reset_after_each=False) -> None:
        super().__init__(quantizer)

        self.__window_size = window_size
        self.__mu = mu
        self.__eps = eps
        self.__reset_after_each = reset_after_each

    def get_unique_identifier(self) -> str:
        result = f"nlms-{self.__window_size}"
        if self.__reset_after_each:
            result += "-rs"
        return result

    def __new_filter(self):
        return FilterNLMS(self.__window_size, mu=self.__mu, eps=self.__eps, w="zeros")

    def _predict(self, input_data):
        orig_shape = input_data.shape
        input_data = input_data.reshape(-1)
        series_length = orig_shape[-1] if self.__reset_after_each else len(input_data)
        w = self.__window_size

        deltas = np.zeros(input_data.shape, dtype=self._quantizer._quantized_dtype)
        reconstruction = np.zeros(input_data.shape, dtype=self._quantizer._original_dtype)
        nlms = self.__new_filter()

        for i in range(len(input_data)):
            position = i % series_length
            if self.__reset_after_each and position == 0:
                nlms = self.__new_filter()

            if position < w + 1:
                deltas[i] = self._quantizer.quantize_single_value(input_data[i])
                reconstruction[i] = self._quantizer.unquantize_single_value(deltas[i])
            else:
                nlms.adapt(reconstruction[i-1], reconstruction[i-1-w:i-1])
                prediction = nlms.predict(reconstruction[i-w:i])

                deltas[i] = self._quantizer.quantize_single_value(input_data[i] - prediction)
                reconstruction[i] = prediction + self._quantizer.unquantize_single_value(deltas[i])

            if np.isnan(reconstruction[i]):
                raise RuntimeError(f"NLMS reconstruction is NaN at index {i}")

        return deltas.reshape(orig_shape)

    def _reconstruct(self, deltas):
        orig_shape = deltas.shape
        deltas = deltas.reshape(-1)
        series_length = orig_shape[-1] if self.__reset_after_each else len(deltas)
        w = self.__window_size

        reconstruction = np.zeros(deltas.shape, dtype=self._quantizer._original_dtype)
        nlms = self.__new_filter()

        for i in range(len(reconstruction)):
            position = i % series_length
            if self.__reset_after_each and position == 0:
                nlms = self.__new_filter()

            if position < w + 1:
                reconstruction[i] = self._quantizer.unquantize_single_value(deltas[i])
            else:
                nlms.adapt(reconstruction[i-1], reconstruction[i-1-w:i-1])
                prediction = nlms.predict(reconstruction[i-w:i])

                reconstruction[i] = prediction + self._quantizer.unquantize_single_value(deltas[i])

        return reconstruction.reshape(orig_shape)
