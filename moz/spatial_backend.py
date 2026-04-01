"""Spatial transform backends for uniform and non-uniform grids."""

from __future__ import annotations

from typing import Callable, Iterable, Protocol

import numpy as np


class SpatialBackend(Protocol):
    """Spatial transform interface for OZ convolution steps."""

    def forward(self, field_r: np.ndarray) -> np.ndarray:
        """Transform field from real space to k space."""

    def inverse(self, field_k: np.ndarray) -> np.ndarray:
        """Transform field from k space to real space."""

    @property
    def k_shape(self) -> tuple[int, ...]:
        """Shape of the k-space grid for a single channel."""

    @property
    def r_shape(self) -> tuple[int, ...]:
        """Shape of the spatial grid for a single channel."""


class FFTSpatialBackend:
    """Spatial backend using FFTs over specified axes."""

    def __init__(self, r_shape: Iterable[int], fft_axes: Iterable[int]) -> None:
        self._r_shape = tuple(int(size) for size in r_shape)
        self._fft_axes = tuple(int(axis) for axis in fft_axes)

    @property
    def k_shape(self) -> tuple[int, ...]:
        return self._r_shape

    @property
    def r_shape(self) -> tuple[int, ...]:
        return self._r_shape

    def forward(self, field_r: np.ndarray) -> np.ndarray:
        field_r = np.asarray(field_r)
        self._validate_shape(field_r, self._r_shape)
        return np.fft.fftn(field_r, axes=self._fft_axes)

    def inverse(self, field_k: np.ndarray) -> np.ndarray:
        field_k = np.asarray(field_k)
        self._validate_shape(field_k, self._r_shape)
        return np.fft.ifftn(field_k, axes=self._fft_axes)

    @staticmethod
    def _validate_shape(field: np.ndarray, r_shape: tuple[int, ...]) -> None:
        if field.shape[: len(r_shape)] != r_shape:
            raise ValueError("field spatial shape does not match backend configuration")


class NUFFTSpatialBackend:
    """Spatial backend wrapping existing NUFFT operators."""

    def __init__(
        self,
        r_shape: Iterable[int],
        k_shape: Iterable[int],
        forward_op: Callable[[np.ndarray], np.ndarray],
        inverse_op: Callable[[np.ndarray], np.ndarray],
    ) -> None:
        self._r_shape = tuple(int(size) for size in r_shape)
        self._k_shape = tuple(int(size) for size in k_shape)
        self._forward_op = forward_op
        self._inverse_op = inverse_op

    @property
    def k_shape(self) -> tuple[int, ...]:
        return self._k_shape

    @property
    def r_shape(self) -> tuple[int, ...]:
        return self._r_shape

    def forward(self, field_r: np.ndarray) -> np.ndarray:
        field_r = np.asarray(field_r)
        spatial_size, channel_shape, arr = self._reshape_to_channels(field_r, self._r_shape)
        if channel_shape:
            out = self._forward_op(arr)
            return self._reshape_from_channels(out, self._k_shape, channel_shape)
        out = self._forward_op(arr)
        return out.reshape(self._k_shape)

    def inverse(self, field_k: np.ndarray) -> np.ndarray:
        field_k = np.asarray(field_k)
        spatial_size, channel_shape, arr = self._reshape_k_to_channels(field_k, self._k_shape)
        if channel_shape:
            out = self._inverse_op(arr)
            return self._reshape_from_channels(out, self._r_shape, channel_shape)
        out = self._inverse_op(arr)
        return out.reshape(self._r_shape)

    @staticmethod
    def _reshape_to_channels(
        field: np.ndarray,
        spatial_shape: tuple[int, ...],
    ) -> tuple[int, tuple[int, ...], np.ndarray]:
        if field.shape[: len(spatial_shape)] != spatial_shape:
            raise ValueError("field spatial shape does not match backend configuration")
        channel_shape = field.shape[len(spatial_shape) :]
        spatial_size = int(np.prod(spatial_shape)) if spatial_shape else 1
        if channel_shape:
            arr = field.reshape(spatial_size, -1).T
            return spatial_size, channel_shape, arr
        return spatial_size, channel_shape, field.reshape(spatial_size)

    @staticmethod
    def _reshape_k_to_channels(
        field: np.ndarray,
        k_shape: tuple[int, ...],
    ) -> tuple[int, tuple[int, ...], np.ndarray]:
        if field.shape[: len(k_shape)] != k_shape:
            raise ValueError("field k-space shape does not match backend configuration")
        channel_shape = field.shape[len(k_shape) :]
        spatial_size = int(np.prod(k_shape)) if k_shape else 1
        if channel_shape:
            n_channels = int(np.prod(channel_shape))
            arr = field.reshape(k_shape + (n_channels,))
            arr = np.moveaxis(arr, -1, 0)
            return spatial_size, channel_shape, arr
        return spatial_size, channel_shape, field.reshape(k_shape)

    @staticmethod
    def _reshape_from_channels(
        field: np.ndarray,
        target_shape: tuple[int, ...],
        channel_shape: tuple[int, ...],
    ) -> np.ndarray:
        if not channel_shape:
            return field.reshape(target_shape)
        n_channels = int(np.prod(channel_shape))
        field = field.reshape((n_channels,) + target_shape)
        field = np.moveaxis(field, 0, -1)
        return field.reshape(target_shape + channel_shape)
