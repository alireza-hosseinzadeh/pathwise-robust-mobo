from __future__ import annotations

"""Optional post-hoc GP smoothing for final recommendation summaries.

This module is intentionally optional.  It depends on scikit-learn and is not
used to define the robust utility.  It only smooths noisy seed/design-level
summaries such as expected survival-contour HV or nondominated share.
"""

from dataclasses import dataclass

import numpy as np

Array = np.ndarray


@dataclass
class GPSmoothingResult:
    model: object
    transform: str
    epsilon: float

    def predict(self, X: Array, *, return_std: bool = True):
        mean_z, std_z = self.model.predict(np.asarray(X, dtype=float), return_std=True)
        mean = inverse_transform_response(mean_z, transform=self.transform, epsilon=self.epsilon)
        if not return_std:
            return mean
        # Delta-method approximation on the transformed scale.
        low_z = mean_z - 1.96 * std_z
        high_z = mean_z + 1.96 * std_z
        low = inverse_transform_response(low_z, transform=self.transform, epsilon=self.epsilon)
        high = inverse_transform_response(high_z, transform=self.transform, epsilon=self.epsilon)
        return mean, low, high


def transform_response(y: Array, *, transform: str, epsilon: float = 1e-12) -> Array:
    y = np.asarray(y, dtype=float)
    if transform == "none":
        return y
    if transform == "log":
        return np.log(np.maximum(y, 0.0) + epsilon)
    if transform == "logit":
        yy = np.clip(y, epsilon, 1.0 - epsilon)
        return np.log(yy / (1.0 - yy))
    raise ValueError("transform must be 'none', 'log', or 'logit'")


def inverse_transform_response(z: Array, *, transform: str, epsilon: float = 1e-12) -> Array:
    z = np.asarray(z, dtype=float)
    if transform == "none":
        return z
    if transform == "log":
        return np.maximum(np.exp(z) - epsilon, 0.0)
    if transform == "logit":
        return 1.0 / (1.0 + np.exp(-z))
    raise ValueError("transform must be 'none', 'log', or 'logit'")


def fit_gp_smoother(
    X: Array,
    y: Array,
    *,
    transform: str = "log",
    epsilon: float = 1e-12,
    random_state: int = 0,
) -> GPSmoothingResult:
    """Fit a scikit-learn Gaussian process smoother.

    Suggested transforms:
    - ``log`` for nonnegative expected HV values;
    - ``logit`` for shares/probabilities in [0, 1].
    """

    try:
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
    except Exception as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "GP smoothing requires scikit-learn. Install with `pip install scikit-learn` "
            "or `pip install -e .[postprocess]`."
        ) from exc

    X = np.asarray(X, dtype=float)
    z = transform_response(y, transform=transform, epsilon=epsilon)
    kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(length_scale=np.ones(X.shape[1]), nu=2.5) + WhiteKernel(noise_level=1e-4)
    model = GaussianProcessRegressor(
        kernel=kernel,
        normalize_y=True,
        n_restarts_optimizer=3,
        random_state=random_state,
    )
    model.fit(X, z)
    return GPSmoothingResult(model=model, transform=transform, epsilon=epsilon)
