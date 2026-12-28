"""Directional output levels from a cross-moment vector and one observed read."""
from typing import NamedTuple

import numpy as np

from trace_read import read


class EnergyOutputs(NamedTuple):
    matched: np.ndarray
    unscaled: np.ndarray
    capped: np.ndarray
    gated: np.ndarray
    gate: np.ndarray
    unit_limit: np.ndarray
    raw_limit: np.ndarray
    absent: np.ndarray


def unit_and_norm(x):
    """Scale components before squaring, preserving the direction of very small vectors."""
    x = np.asarray(x, dtype=float)
    scale = np.max(np.abs(x), axis=-1, keepdims=True)
    scaled = np.divide(x, scale, out=np.zeros_like(x), where=scale > 0)
    norm = np.linalg.norm(scaled, axis=-1, keepdims=True)
    unit = np.divide(scaled, norm, out=np.zeros_like(x), where=norm > 0)
    return unit, (scale*norm)[..., 0]


def estimate(observed, direction, raw):
    """Bound the predicted length first by one and then by the ordinary read length."""
    u, signal = unit_and_norm(direction)
    unit, size = unit_and_norm(read(observed, u))
    raw_size = np.linalg.norm(raw, axis=-1)
    absent = (signal == 0) | (size == 0)
    length = np.divide(np.minimum(signal, size), size, out=np.zeros_like(size), where=~absent)
    gate = np.divide(np.minimum(length, raw_size), raw_size, out=np.zeros_like(raw_size),
                     where=raw_size > 0)
    matched = np.where(absent[..., None], raw, raw_size[..., None]*unit)
    return EnergyOutputs(matched, read(observed, direction), length[..., None]*unit,
                         gate[..., None]*matched, gate, (signal > size) & ~absent,
                         length > raw_size, absent)
