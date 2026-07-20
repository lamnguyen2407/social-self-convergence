from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np

Vector = Mapping[str, float]


def as_array(vector: Vector, traits: Sequence[str]) -> np.ndarray:
    return np.asarray([float(vector[t]) for t in traits], dtype=float)


def euclidean(a: Vector, b: Vector, traits: Sequence[str]) -> float:
    return float(np.linalg.norm(as_array(a, traits) - as_array(b, traits)))


def movement(pre: Vector, post: Vector, traits: Sequence[str]) -> float:
    return euclidean(pre, post, traits)


def projection_toward_partner(
    self_pre: Vector,
    self_post: Vector,
    partner_pre: Vector,
    traits: Sequence[str],
    eps: float = 1e-12,
) -> float:
    """Positive means movement toward the partner's initial position."""
    p0 = as_array(self_pre, traits)
    p1 = as_array(self_post, traits)
    q0 = as_array(partner_pre, traits)
    direction = q0 - p0
    norm = float(np.linalg.norm(direction))
    if norm <= eps:
        return 0.0
    return float(np.dot(p1 - p0, direction / norm))


def alignment_metrics(
    pre_a: Vector,
    pre_b: Vector,
    post_a: Vector,
    post_b: Vector,
    traits: Sequence[str],
    scale_min: float = 1.0,
    scale_max: float = 10.0,
    eps: float = 1e-12,
) -> dict[str, float | None]:
    pre_distance = euclidean(pre_a, pre_b, traits)
    post_distance = euclidean(post_a, post_b, traits)
    raw = pre_distance - post_distance
    relative = raw / pre_distance if pre_distance > eps else None
    max_distance = (scale_max - scale_min) * math.sqrt(len(traits))

    return {
        "pre_distance": pre_distance,
        "post_distance": post_distance,
        "alignment_raw": raw,
        "alignment_relative": relative,
        "alignment_scale_normalized": raw / max_distance,
        "movement_a": movement(pre_a, post_a, traits),
        "movement_b": movement(pre_b, post_b, traits),
        "toward_partner_a": projection_toward_partner(pre_a, post_a, pre_b, traits),
        "toward_partner_b": projection_toward_partner(pre_b, post_b, pre_a, traits),
    }
