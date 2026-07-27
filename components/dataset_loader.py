"""
components/dataset_loader.py
Componente reutilizable de carga de datos para todos los módulos de regresión.
Soporta: datos sintéticos y datasets clásicos bundled.
"""
import streamlit as st

from utils.data_generators import generate_synthetic_regression


# ─────────────────────────────────────────────────────────────────────────────
# Catálogo de datasets clásicos
# ─────────────────────────────────────────────────────────────────────────────
CLASSIC_DATASETS = {
    "diabetes": {
        "label": "Diabetes — IMC → Progresión de la enfermedad",
        "description": (
            "Dataset clásico de Stanford (n=442). La variable X es el Índice de Masa Corporal "
            "normalizado; Y es una medida de la progresión de la diabetes después de un año. "
            "Fuente: Efron et al. (2004)."
        ),
        "feature_name": "IMC (normalizado)",
        "target_name": "Progresión de Diabetes (1 año)",
        "loader": "diabetes",
        "feature_col": 2,
    },
    "advertising": {
        "label": "Advertising — Inversión en TV → Ventas",
        "description": (
            "Dataset clásico de marketing (n=200). X es el presupuesto de publicidad en TV "
            "(miles de USD); Y son las ventas del producto (miles de unidades). "
            "Basado en James et al. — 'An Introduction to Statistical Learning'."
        ),
        "feature_name": "Presupuesto TV (miles USD)",
        "target_name": "Ventas (miles de unidades)",
        "loader": "advertising",
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# Cargadores de datasets clásicos (lazy import para velocidad)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Cargando dataset…")
def _load_diabetes():
    from sklearn.datasets import load_diabetes
    data = load_diabetes()
    return data.data[:, 2], data.target


@st.cache_data(show_spinner="Cargando Advertising dataset…")
def _load_advertising():
    import pathlib
    csv_path = pathlib.Path(__file__).parent.parent / "assets" / "advertising.csv"
    import pandas as pd
    df = pd.read_csv(csv_path)
    return df.iloc[:, 0].values.astype(float), df.iloc[:, 1].values.astype(float)


# ─────────────────────────────────────────────────────────────────────────────
# Componente principal
# ─────────────────────────────────────────────────────────────────────────────
def render_dataset_loader(key_prefix: str = "rl") -> tuple:
    """
    Renderiza la UI de selección de datos y retorna (X, y, meta).

    Parameters
    ----------
    key_prefix : str
        Prefijo para keys de session_state (evita colisiones entre módulos).

    Returns
    -------
    X : np.ndarray | None
    y : np.ndarray | None
    meta : dict con feature_name, target_name, dataset_name, is_synthetic, etc.
    """
    st.markdown("### 📂 Fuente de Datos")

    source = st.radio(
        "Selecciona la fuente:",
        ["🔬 Sintético", "📚 Dataset Clásico"],
        horizontal=True,
        key=f"{key_prefix}_source",
    )

    st.markdown("---")

    # ── SINTÉTICO ─────────────────────────────────────────────────────────────
    if source == "🔬 Sintético":
        col1, col2 = st.columns(2)
        with col1:
            n = st.slider("Observaciones (n)", 20, 600, 120, 10,
                          key=f"{key_prefix}_n",
                          help="Número de puntos en el dataset.")
            slope = st.slider("Pendiente real β₁", -6.0, 6.0, 2.0, 0.1,
                              key=f"{key_prefix}_slope")
        with col2:
            intercept = st.slider("Intercepto real β₀", -10.0, 10.0, 5.0, 0.5,
                                  key=f"{key_prefix}_intercept")
            noise = st.slider("Ruido σ (std del error)", 0.1, 12.0, 2.0, 0.1,
                              key=f"{key_prefix}_noise",
                              help="A mayor σ, más dispersión alrededor de la recta.")

        seed = st.number_input("Semilla aleatoria", 0, 9999, 42,
                               key=f"{key_prefix}_seed")

        X, y = generate_synthetic_regression(n, slope, intercept, noise, int(seed))

        meta = {
            "feature_name": "X (Variable Sintética)",
            "target_name": "Y (Variable Objetivo)",
            "dataset_name": "Dataset Sintético Generado",
            "is_synthetic": True,
            "true_slope": slope,
            "true_intercept": intercept,
            "true_noise": noise,
        }
        return X, y, meta

    # ── CLÁSICO ───────────────────────────────────────────────────────────────
    elif source == "📚 Dataset Clásico":
        ds_key = st.selectbox(
            "Selecciona el dataset:",
            list(CLASSIC_DATASETS.keys()),
            format_func=lambda k: CLASSIC_DATASETS[k]["label"],
            key=f"{key_prefix}_classic",
        )
        ds = CLASSIC_DATASETS[ds_key]

        with st.expander("ℹ️ Descripción del dataset"):
            st.markdown(ds["description"])

        try:
            if ds["loader"] == "diabetes":
                X, y = _load_diabetes()
            elif ds["loader"] == "advertising":
                X, y = _load_advertising()
            else:
                st.error("Dataset no reconocido.")
                return None, None, {}
        except Exception as e:
            st.error(f"Error al cargar el dataset: {e}")
            return None, None, {}

        meta = {
            "feature_name": ds["feature_name"],
            "target_name": ds["target_name"],
            "dataset_name": ds["label"],
            "is_synthetic": False,
        }
        return X, y, meta

