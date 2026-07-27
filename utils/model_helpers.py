"""
utils/model_helpers.py
Wrappers de sklearn y funciones matemáticas para el módulo de Regresión Lineal Simple.
"""
import numpy as np
import scipy.stats as stats
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error


# ─────────────────────────────────────────────────────────────────────────────
# OLS Fitting
# ─────────────────────────────────────────────────────────────────────────────

def fit_ols(
    X: np.ndarray,
    y: np.ndarray,
    fit_intercept: bool = True,
) -> tuple:
    """
    Ajusta Regresión Lineal Simple con OLS via scikit-learn.

    Returns
    -------
    model, beta0, beta1, y_pred, residuals, metrics : tuple
    """
    model = LinearRegression(fit_intercept=fit_intercept)
    X_2d = X.reshape(-1, 1)
    model.fit(X_2d, y)
    y_pred = model.predict(X_2d)

    beta0 = float(model.intercept_) if fit_intercept else 0.0
    beta1 = float(model.coef_[0])
    residuals = y - y_pred

    metrics = {
        "r2": float(r2_score(y, y_pred)),
        "mse": float(mean_squared_error(y, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y, y_pred))),
        "mae": float(mean_absolute_error(y, y_pred)),
        "n": int(len(y)),
    }
    return model, beta0, beta1, y_pred, residuals, metrics


# ─────────────────────────────────────────────────────────────────────────────
# Train/Test Split + Fit
# ─────────────────────────────────────────────────────────────────────────────

def split_fit_ols(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.30,
    seed: int = 42,
    fit_intercept: bool = True,
) -> dict:
    """
    Divide en train/test, ajusta OLS SOLO en train, y evalúa en ambos.

    El modelo (coeficientes, residuos, inferencia) es propiedad del conjunto de
    ENTRENAMIENTO. El conjunto de PRUEBA sirve para medir generalización
    fuera de muestra (R²/RMSE test), evidenciando el optimismo del R² in-sample.

    Returns
    -------
    dict con:
      X_train, y_train, X_test, y_test,
      model, beta0, beta1,
      y_pred_train, residuals_train, y_pred_test, residuals_test,
      metrics_train (r2, mse, rmse, mae, n),
      metrics_test  (r2, rmse, n)
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed
    )

    model = LinearRegression(fit_intercept=fit_intercept)
    model.fit(X_train.reshape(-1, 1), y_train)

    beta0 = float(model.intercept_) if fit_intercept else 0.0
    beta1 = float(model.coef_[0])

    y_pred_train = model.predict(X_train.reshape(-1, 1))
    y_pred_test = model.predict(X_test.reshape(-1, 1))
    residuals_train = y_train - y_pred_train
    residuals_test = y_test - y_pred_test

    metrics_train = {
        "r2": float(r2_score(y_train, y_pred_train)),
        "mse": float(mean_squared_error(y_train, y_pred_train)),
        "rmse": float(np.sqrt(mean_squared_error(y_train, y_pred_train))),
        "mae": float(mean_absolute_error(y_train, y_pred_train)),
        "n": int(len(y_train)),
    }
    metrics_test = {
        "r2": float(r2_score(y_test, y_pred_test)),
        "mse": float(mean_squared_error(y_test, y_pred_test)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred_test))),
        "mae": float(mean_absolute_error(y_test, y_pred_test)),
        "n": int(len(y_test)),
    }

    return {
        "X_train": X_train, "y_train": y_train,
        "X_test": X_test, "y_test": y_test,
        "model": model, "beta0": beta0, "beta1": beta1,
        "y_pred_train": y_pred_train, "residuals_train": residuals_train,
        "y_pred_test": y_pred_test, "residuals_test": residuals_test,
        "metrics_train": metrics_train, "metrics_test": metrics_test,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Inferencia sobre los coeficientes (SE, t, p-valor, IC)
# ─────────────────────────────────────────────────────────────────────────────

def inferential_stats(
    X: np.ndarray,
    y: np.ndarray,
    beta0: float,
    beta1: float,
    alpha: float = 0.05,
) -> dict:
    """
    Estadística inferencial para RLS, calculada sobre el conjunto de
    ENTRENAMIENTO (la muestra sobre la que se ajustó el modelo).

    Fundamento (bajo Gauss-Markov + normalidad):
        σ̂² = SSE / (n − 2)
        SE(β₁) = √(σ̂² / S_XX)
        SE(β₀) = √(σ̂² · (1/n + x̄²/S_XX))
        t_j    = β_j / SE(β_j),   con df = n − 2
        IC     = β_j ± t_{crit} · SE(β_j)

    Returns
    -------
    dict con: n, df, sse, sigma2, sigma, sxx, x_mean,
              se_b0, se_b1, t_b0, t_b1, p_b0, p_b1,
              t_crit, ci_b0 (tuple), ci_b1 (tuple), conf_level
    """
    n = int(len(y))
    df = n - 2
    x_mean = float(X.mean())
    sxx = float(np.sum((X - x_mean) ** 2))

    y_pred = beta0 + beta1 * X
    sse = float(np.sum((y - y_pred) ** 2))

    # Guardas numéricas para muestras muy pequeñas o X constante
    if df < 1 or sxx <= 0:
        nan = float("nan")
        return {
            "n": n, "df": df, "sse": sse, "sigma2": nan, "sigma": nan,
            "sxx": sxx, "x_mean": x_mean,
            "se_b0": nan, "se_b1": nan, "t_b0": nan, "t_b1": nan,
            "p_b0": nan, "p_b1": nan, "t_crit": nan,
            "ci_b0": (nan, nan), "ci_b1": (nan, nan),
            "conf_level": 1 - alpha, "valid": False,
        }

    sigma2 = sse / df
    sigma = float(np.sqrt(sigma2))

    se_b1 = float(np.sqrt(sigma2 / sxx))
    se_b0 = float(np.sqrt(sigma2 * (1.0 / n + x_mean ** 2 / sxx)))

    t_b1 = beta1 / se_b1 if se_b1 > 0 else float("nan")
    t_b0 = beta0 / se_b0 if se_b0 > 0 else float("nan")

    # p-valor bilateral con distribución t de Student
    p_b1 = float(2 * stats.t.sf(abs(t_b1), df))
    p_b0 = float(2 * stats.t.sf(abs(t_b0), df))

    t_crit = float(stats.t.ppf(1 - alpha / 2, df))
    ci_b1 = (beta1 - t_crit * se_b1, beta1 + t_crit * se_b1)
    ci_b0 = (beta0 - t_crit * se_b0, beta0 + t_crit * se_b0)

    return {
        "n": n, "df": df, "sse": sse, "sigma2": sigma2, "sigma": sigma,
        "sxx": sxx, "x_mean": x_mean,
        "se_b0": se_b0, "se_b1": se_b1,
        "t_b0": float(t_b0), "t_b1": float(t_b1),
        "p_b0": p_b0, "p_b1": p_b1, "t_crit": t_crit,
        "ci_b0": ci_b0, "ci_b1": ci_b1,
        "conf_level": 1 - alpha, "valid": True,
    }


# ─────────────────────────────────────────────────────────────────────────────
# ANOVA Decomposition
# ─────────────────────────────────────────────────────────────────────────────

def compute_ss(y: np.ndarray, y_pred: np.ndarray) -> dict:
    """Calcula SST, SSR y SSE."""
    y_mean = y.mean()
    SST = float(np.sum((y - y_mean) ** 2))
    SSR = float(np.sum((y_pred - y_mean) ** 2))
    SSE = float(np.sum((y - y_pred) ** 2))
    return {"SST": SST, "SSR": SSR, "SSE": SSE}


# ─────────────────────────────────────────────────────────────────────────────
# Manual OLS Formulas (for Tab Entrenamiento verification)
# ─────────────────────────────────────────────────────────────────────────────

def ols_manual(X: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float]:
    """
    Calcula β₀ y β₁ con las fórmulas directas para verificación didáctica.
    Returns: Sxy, Sxx, beta1, beta0
    """
    x_mean, y_mean = X.mean(), y.mean()
    Sxy = float(np.sum((X - x_mean) * (y - y_mean)))
    Sxx = float(np.sum((X - x_mean) ** 2))
    beta1 = Sxy / Sxx
    beta0 = y_mean - beta1 * x_mean
    return Sxy, Sxx, beta1, beta0


# ─────────────────────────────────────────────────────────────────────────────
# Gradient Descent
# ─────────────────────────────────────────────────────────────────────────────

def gradient_descent_trajectory(
    X: np.ndarray,
    y: np.ndarray,
    learning_rate: float = 0.05,
    n_iterations: int = 150,
) -> list[dict]:
    """
    Ejecuta Gradient Descent sobre datos normalizados y retorna la trayectoria.
    Los datos se normalizan internamente para estabilidad numérica.

    Returns
    -------
    history : list of dicts with keys: iter, b0, b1, cost
    """
    # Normalizar para estabilidad
    X_n = (X - X.mean()) / (X.std() + 1e-10)
    y_n = (y - y.mean()) / (y.std() + 1e-10)

    n = len(X_n)
    b0, b1 = 0.0, 0.0
    history = []

    for i in range(n_iterations):
        y_pred = b0 + b1 * X_n
        cost = float(np.mean((y_n - y_pred) ** 2))
        history.append({"iter": i, "b0": b0, "b1": b1, "cost": cost})

        # Gradientes
        db0 = (-2.0 / n) * np.sum(y_n - y_pred)
        db1 = (-2.0 / n) * np.sum((y_n - y_pred) * X_n)

        b0 -= learning_rate * db0
        b1 -= learning_rate * db1

    return history


# ─────────────────────────────────────────────────────────────────────────────
# Diagnostic helpers
# ─────────────────────────────────────────────────────────────────────────────

def durbin_watson(residuals: np.ndarray) -> float:
    """Estadístico de Durbin-Watson para autocorrelación de residuales."""
    diff = np.diff(residuals)
    return float(np.sum(diff ** 2) / (np.sum(residuals ** 2) + 1e-10))
