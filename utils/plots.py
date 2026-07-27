"""
utils/plots.py
Funciones de visualización Plotly reutilizables para toda la suite.
"""
import numpy as np
import plotly.graph_objects as go
import scipy.stats as stats

# ─────────────────────────────────────────────────────────────────────────────
# Paleta de colores consistente
# ─────────────────────────────────────────────────────────────────────────────
C = {
    "primary":   "#2563EB",   # azul — regresión
    "line":      "#DC2626",   # rojo — recta ajustada
    "accent":    "#059669",   # verde — línea manual / correcta
    "purple":    "#7C3AED",   # púrpura — media ȳ
    "warning":   "#D97706",   # naranja — residuales
    "test":      "#EA580C",    # naranja fuerte — puntos de prueba (test)
    "band_conf": "rgba(37,99,235,0.22)",   # banda de confianza (media)
    "band_pred": "rgba(217,119,6,0.16)",   # banda de predicción (individual)
    "data_bg":   "rgba(37,99,235,0.12)",
    "grid":      "rgba(15,23,42,0.06)",
    "bg":        "rgba(0,0,0,0)",
}

_layout_base = dict(
    plot_bgcolor=C["bg"],
    paper_bgcolor=C["bg"],
    font=dict(family="sans-serif", size=13, color="#0F172A"),
    margin=dict(t=48, b=40, l=48, r=24),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)

def _apply_grid(fig):
    fig.update_xaxes(gridcolor=C["grid"], zerolinecolor=C["grid"])
    fig.update_yaxes(gridcolor=C["grid"], zerolinecolor=C["grid"])
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 1. Scatter + Recta de Regresión
# ─────────────────────────────────────────────────────────────────────────────
def plot_scatter_regression(
    X, y, beta0, beta1,
    show_residuals=False,
    beta0_manual=None,
    beta1_manual=None,
    feature_name="X",
    target_name="Y",
    X_test=None,
    y_test=None,
):
    """
    Scatter con recta OLS, residuales opcionales y recta manual (modo adivina).
    Si se pasan X_test/y_test, los puntos de prueba se dibujan en color distinto.
    """
    # El rango de la recta cubre train + test si test está presente
    x_all_min = X.min() if X_test is None else min(X.min(), X_test.min())
    x_all_max = X.max() if X_test is None else max(X.max(), X_test.max())
    X_line = np.linspace(x_all_min, x_all_max, 300)
    y_line = beta0 + beta1 * X_line
    y_pred = beta0 + beta1 * X

    fig = go.Figure()

    train_label = "Datos" if X_test is None else "Entrenamiento (train)"

    # Puntos de datos (entrenamiento)
    fig.add_trace(go.Scatter(
        x=X, y=y, mode="markers",
        marker=dict(color=C["primary"], size=8, opacity=0.65,
                    line=dict(color="white", width=1)),
        name=train_label,
        hovertemplate=f"<b>{feature_name}</b>: %{{x:.3f}}<br>"
                      f"<b>{target_name}</b>: %{{y:.3f}}<extra></extra>",
    ))

    # Puntos de prueba (test) — color contrastante
    if X_test is not None and y_test is not None:
        fig.add_trace(go.Scatter(
            x=X_test, y=y_test, mode="markers",
            marker=dict(color=C["test"], size=8, opacity=0.75, symbol="diamond",
                        line=dict(color="white", width=1)),
            name="Prueba (test)",
            hovertemplate=f"<b>{feature_name}</b>: %{{x:.3f}}<br>"
                          f"<b>{target_name}</b>: %{{y:.3f}}<extra></extra>",
        ))

    # Residuales (líneas verticales) — una sola traza con NaN como separadores
    if show_residuals:
        res_x, res_y = [], []
        for xi, yi, ypi in zip(X, y, y_pred):
            res_x += [xi, xi, np.nan]
            res_y += [ypi, yi, np.nan]
        fig.add_trace(go.Scatter(
            x=res_x, y=res_y, mode="lines",
            line=dict(color=C["warning"], width=1, dash="dot"),
            name="Residuales (eᵢ)",
            hoverinfo="skip",
        ))

    # Recta OLS
    fig.add_trace(go.Scatter(
        x=X_line, y=y_line, mode="lines",
        line=dict(color=C["line"], width=2.5),
        name=f"ŷ = {beta0:.3f} + {beta1:.3f}·x  (OLS)",
    ))

    # Recta manual (modo adivina)
    if beta0_manual is not None and beta1_manual is not None:
        y_manual_line = beta0_manual + beta1_manual * X_line
        fig.add_trace(go.Scatter(
            x=X_line, y=y_manual_line, mode="lines",
            line=dict(color=C["accent"], width=2, dash="dash"),
            name=f"Tu recta: {beta0_manual:.3f} + {beta1_manual:.3f}·x",
        ))

    fig.update_layout(
        title=dict(text="Diagrama de Dispersión con Recta de Regresión", font=dict(size=15)),
        xaxis_title=feature_name,
        yaxis_title=target_name,
        height=460,
        **_layout_base,
    )
    return _apply_grid(fig)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Descomposición SST = SSR + SSE
# ─────────────────────────────────────────────────────────────────────────────
def plot_anova_decomposition(X, y, beta0, beta1, feature_name="X", target_name="Y"):
    """Visualiza la descomposición de varianza SST = SSR + SSE."""
    y_pred = beta0 + beta1 * X
    y_mean = y.mean()
    X_line = np.linspace(X.min(), X.max(), 300)

    # Punto representativo (índice del valor mediano de X)
    idx = int(np.argsort(X)[len(X) // 2])
    xi, yi, ypi = float(X[idx]), float(y[idx]), float(y_pred[idx])

    fig = go.Figure()

    # Puntos
    fig.add_trace(go.Scatter(
        x=X, y=y, mode="markers",
        marker=dict(color=C["primary"], size=7, opacity=0.5),
        name="Datos",
    ))
    # Recta ajustada
    fig.add_trace(go.Scatter(
        x=X_line, y=beta0 + beta1 * X_line, mode="lines",
        line=dict(color=C["line"], width=2),
        name="Recta ajustada ŷ",
    ))
    # Línea de la media
    fig.add_hline(
        y=y_mean, line_dash="dash", line_color=C["purple"],
        line_width=1.8,
        annotation_text=f"ȳ = {y_mean:.2f}",
        annotation_position="right",
        annotation_font_color=C["purple"],
    )

    # SST: yi → ȳ  (rojo oscuro)
    fig.add_annotation(
        x=xi, y=y_mean, ax=xi, ay=yi,
        xref="x", yref="y", axref="x", ayref="y",
        arrowhead=3, arrowwidth=2.5, arrowcolor="#DC2626",
        text="", showarrow=True,
    )
    # SSR: ȳ → ŷi  (verde)
    fig.add_annotation(
        x=xi, y=ypi, ax=xi, ay=y_mean,
        xref="x", yref="y", axref="x", ayref="y",
        arrowhead=3, arrowwidth=2.5, arrowcolor=C["accent"],
        text="", showarrow=True,
    )
    # SSE: ŷi → yi  (naranja)
    fig.add_annotation(
        x=xi + 0.15, y=yi, ax=xi + 0.15, ay=ypi,
        xref="x", yref="y", axref="x", ayref="y",
        arrowhead=3, arrowwidth=2.5, arrowcolor=C["warning"],
        text="", showarrow=True,
    )

    # Leyenda de flechas
    for label, color in [("SST: yᵢ − ȳ", "#DC2626"),
                          ("SSR: ŷᵢ − ȳ", C["accent"]),
                          ("SSE: yᵢ − ŷᵢ", C["warning"])]:
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode="lines",
            line=dict(color=color, width=2.5), name=label,
        ))

    fig.update_layout(
        title=dict(text="Descomposición SST = SSR + SSE", font=dict(size=15)),
        xaxis_title=feature_name, yaxis_title=target_name,
        height=460, **_layout_base,
    )
    return _apply_grid(fig)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Residuales vs. Ajustados
# ─────────────────────────────────────────────────────────────────────────────
def plot_residuals_vs_fitted(y_pred, residuals):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=y_pred, y=residuals, mode="markers",
        marker=dict(color=C["primary"], size=7, opacity=0.6,
                    line=dict(color="white", width=0.8)),
        name="Residuales",
        hovertemplate="Predicho: %{x:.3f}<br>Residual: %{y:.3f}<extra></extra>",
    ))
    fig.add_hline(y=0, line_dash="dash", line_color=C["line"], line_width=1.8)
    fig.update_layout(
        title=dict(text="Residuales vs. Valores Ajustados", font=dict(size=14)),
        xaxis_title="Valores Ajustados (ŷ)",
        yaxis_title="Residuales (y − ŷ)",
        height=380, **_layout_base,
    )
    return _apply_grid(fig)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Q-Q Plot
# ─────────────────────────────────────────────────────────────────────────────
def plot_qq(residuals):
    (osm, osr), (slope, intercept, _) = stats.probplot(residuals, dist="norm")
    line_x = np.array([min(osm), max(osm)])
    line_y = slope * line_x + intercept

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=osm, y=osr, mode="markers",
        marker=dict(color=C["primary"], size=7, opacity=0.65,
                    line=dict(color="white", width=0.8)),
        name="Cuantiles observados",
    ))
    fig.add_trace(go.Scatter(
        x=line_x, y=line_y, mode="lines",
        line=dict(color=C["line"], width=2, dash="dash"),
        name="Distribución normal",
    ))
    fig.update_layout(
        title=dict(text="Gráfico Q-Q (Normal)", font=dict(size=14)),
        xaxis_title="Cuantiles Teóricos",
        yaxis_title="Cuantiles Observados",
        height=380, **_layout_base,
    )
    return _apply_grid(fig)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Histograma de Residuales + Normal teórica
# ─────────────────────────────────────────────────────────────────────────────
def plot_residuals_histogram(residuals):
    x_norm = np.linspace(residuals.min(), residuals.max(), 200)
    y_norm = stats.norm.pdf(x_norm, residuals.mean(), residuals.std())

    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=residuals, nbinsx=25, name="Residuales",
        marker_color=C["primary"], opacity=0.70,
        histnorm="probability density",
    ))
    fig.add_trace(go.Scatter(
        x=x_norm, y=y_norm, mode="lines",
        line=dict(color=C["line"], width=2.5),
        name="Normal teórica N(0, σ²)",
    ))
    fig.update_layout(
        title=dict(text="Distribución de Residuales", font=dict(size=14)),
        xaxis_title="Residual",
        yaxis_title="Densidad",
        height=380, **_layout_base,
    )
    return _apply_grid(fig)


# ─────────────────────────────────────────────────────────────────────────────
# 6. Superficie de Costo (Contour 2D) — datos normalizados
# ─────────────────────────────────────────────────────────────────────────────
def plot_cost_surface(X, y, n_points: int = 60):
    """
    Superficie de costo J(β₀, β₁) sobre datos normalizados.
    Marca el mínimo global y la trayectoria del GD si se provee.
    """
    X_n = (X - X.mean()) / (X.std() + 1e-10)
    y_n = (y - y.mean()) / (y.std() + 1e-10)

    b0_range = np.linspace(-2.5, 2.5, n_points)
    b1_range = np.linspace(-2.5, 2.5, n_points)
    B0, B1 = np.meshgrid(b0_range, b1_range)

    J = np.zeros_like(B0)
    for i in range(n_points):
        for j in range(n_points):
            yp = B0[i, j] + B1[i, j] * X_n
            J[i, j] = np.mean((y_n - yp) ** 2)

    fig = go.Figure()
    fig.add_trace(go.Contour(
        x=b1_range, y=b0_range, z=J,
        colorscale="Blues",
        contours=dict(showlabels=True, labelfont=dict(size=10)),
        colorbar=dict(title="J(β)"),
        name="Costo MSE",
    ))
    # Mínimo
    fig.add_trace(go.Scatter(
        x=[0], y=[0], mode="markers",
        marker=dict(color=C["line"], size=14, symbol="star"),
        name="Mínimo (datos norm.)",
    ))
    fig.update_layout(
        title=dict(text="Superficie de Costo J(β₀, β₁) — Datos Normalizados", font=dict(size=14)),
        xaxis_title="β₁ (pendiente)",
        yaxis_title="β₀ (intercepto)",
        height=420, **_layout_base,
    )
    return _apply_grid(fig)


# ─────────────────────────────────────────────────────────────────────────────
# 7. Costo vs. Iteraciones (Gradient Descent)
# ─────────────────────────────────────────────────────────────────────────────
def plot_gd_cost(history: list[dict]):
    iters = [h["iter"] for h in history]
    costs = [h["cost"] for h in history]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=iters, y=costs, mode="lines",
        line=dict(color=C["primary"], width=2.5),
        name="J (MSE normalizado)",
        fill="tozeroy",
        fillcolor="rgba(37,99,235,0.08)",
    ))
    fig.update_layout(
        title=dict(text="Convergencia del Gradient Descent — Costo vs. Iteración",
                   font=dict(size=14)),
        xaxis_title="Iteración",
        yaxis_title="J(β) = MSE",
        height=380, **_layout_base,
    )
    return _apply_grid(fig)


# ─────────────────────────────────────────────────────────────────────────────
# 8. Trayectoria GD sobre superficie de costo
# ─────────────────────────────────────────────────────────────────────────────
def plot_gd_trajectory(history: list[dict], X, y, n_points: int = 50):
    """Superpone la trayectoria del GD sobre el contour de costo."""
    fig = plot_cost_surface(X, y, n_points)

    b0_traj = [h["b0"] for h in history]
    b1_traj = [h["b1"] for h in history]

    fig.add_trace(go.Scatter(
        x=b1_traj, y=b0_traj, mode="lines+markers",
        line=dict(color=C["warning"], width=2),
        marker=dict(size=4, color=C["warning"]),
        name="Trayectoria GD",
    ))
    # Punto inicial
    fig.add_trace(go.Scatter(
        x=[b1_traj[0]], y=[b0_traj[0]], mode="markers",
        marker=dict(color=C["accent"], size=12, symbol="circle"),
        name="Inicio (0, 0)",
    ))
    fig.update_layout(
        title=dict(text="Trayectoria del Gradient Descent sobre Superficie de Costo",
                   font=dict(size=14)),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 9. Bandas de Confianza (media) vs. Predicción (individual)
# ─────────────────────────────────────────────────────────────────────────────
def plot_regression_bands(
    X, y, beta0, beta1, inf: dict,
    band: str = "both",           # "confidence" | "prediction" | "both"
    X_test=None, y_test=None,
    feature_name="X", target_name="Y",
):
    """
    Dibuja la recta OLS con banda de CONFIANZA (para la media E[y|x]) y/o
    banda de PREDICCIÓN (para una nueva observación individual).

    Fórmulas (para un x₀ dado), con σ̂, n, x̄, S_XX, df del ajuste en train:
        ŷ₀            = β₀ + β₁·x₀
        SE_media(x₀)  = σ̂ · √( 1/n + (x₀−x̄)²/S_XX )
        SE_pred(x₀)   = σ̂ · √( 1 + 1/n + (x₀−x̄)²/S_XX )
        banda = ŷ₀ ± t_crit · SE(x₀)

    La banda de predicción es SIEMPRE más ancha: el "1" extra bajo la raíz
    contabiliza el ruido irreducible de una observación nueva. Ambas son
    mínimas en x̄ y se abren hiperbólicamente hacia los extremos.
    """
    sigma = inf["sigma"]; n = inf["n"]; x_mean = inf["x_mean"]
    sxx = inf["sxx"]; t_crit = inf["t_crit"]

    x_all_min = X.min() if X_test is None else min(X.min(), X_test.min())
    x_all_max = X.max() if X_test is None else max(X.max(), X_test.max())
    xg = np.linspace(x_all_min, x_all_max, 300)
    yhat = beta0 + beta1 * xg

    lev = (xg - x_mean) ** 2 / sxx           # "leverage" del punto
    se_mean = sigma * np.sqrt(1.0 / n + lev)
    se_pred = sigma * np.sqrt(1.0 + 1.0 / n + lev)

    ci_lo, ci_hi = yhat - t_crit * se_mean, yhat + t_crit * se_mean
    pi_lo, pi_hi = yhat - t_crit * se_pred, yhat + t_crit * se_pred

    conf_pct = int(round(inf["conf_level"] * 100))
    fig = go.Figure()

    # ── Banda de predicción (más ancha) primero, para que quede al fondo ──
    if band in ("prediction", "both"):
        fig.add_trace(go.Scatter(
            x=np.concatenate([xg, xg[::-1]]),
            y=np.concatenate([pi_hi, pi_lo[::-1]]),
            fill="toself", fillcolor=C["band_pred"],
            line=dict(color="rgba(0,0,0,0)"),
            name=f"Banda de predicción {conf_pct}%",
            hoverinfo="skip",
        ))

    # ── Banda de confianza (para la media) ──
    if band in ("confidence", "both"):
        fig.add_trace(go.Scatter(
            x=np.concatenate([xg, xg[::-1]]),
            y=np.concatenate([ci_hi, ci_lo[::-1]]),
            fill="toself", fillcolor=C["band_conf"],
            line=dict(color="rgba(0,0,0,0)"),
            name=f"Banda de confianza {conf_pct}% (media)",
            hoverinfo="skip",
        ))

    # ── Puntos de entrenamiento ──
    fig.add_trace(go.Scatter(
        x=X, y=y, mode="markers",
        marker=dict(color=C["primary"], size=7, opacity=0.6,
                    line=dict(color="white", width=0.8)),
        name="Entrenamiento (train)",
        hovertemplate=f"{feature_name}: %{{x:.3f}}<br>{target_name}: %{{y:.3f}}<extra></extra>",
    ))

    # ── Puntos de prueba (opcional) ──
    if X_test is not None and y_test is not None:
        fig.add_trace(go.Scatter(
            x=X_test, y=y_test, mode="markers",
            marker=dict(color=C["test"], size=7, opacity=0.75, symbol="diamond",
                        line=dict(color="white", width=0.8)),
            name="Prueba (test)",
            hovertemplate=f"{feature_name}: %{{x:.3f}}<br>{target_name}: %{{y:.3f}}<extra></extra>",
        ))

    # ── Recta OLS ──
    fig.add_trace(go.Scatter(
        x=xg, y=yhat, mode="lines",
        line=dict(color=C["line"], width=2.5),
        name=f"ŷ = {beta0:.3f} + {beta1:.3f}·x",
    ))

    fig.update_layout(
        title=dict(text="Recta OLS con Bandas de Confianza y Predicción", font=dict(size=15)),
        xaxis_title=feature_name, yaxis_title=target_name,
        height=460, **_layout_base,
    )
    return _apply_grid(fig)
