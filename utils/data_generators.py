"""
utils/data_generators.py
Generadores de datos sintéticos para la suite educativa.
"""
import numpy as np


def generate_synthetic_regression(
    n_samples: int = 100,
    slope: float = 2.0,
    intercept: float = 5.0,
    noise: float = 1.5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Genera datos de regresión lineal simple con relación Y = β₀ + β₁·X + ε.

    Parameters
    ----------
    n_samples : int
        Número de observaciones.
    slope : float
        Pendiente verdadera (β₁).
    intercept : float
        Intercepto verdadero (β₀).
    noise : float
        Desviación estándar del ruido gaussiano.
    seed : int
        Semilla para reproducibilidad.

    Returns
    -------
    X, y : np.ndarray
        Arrays 1-D de features y target.
    """
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 10, n_samples)
    epsilon = rng.normal(0, noise, n_samples)
    y = intercept + slope * X + epsilon
    return X, y
