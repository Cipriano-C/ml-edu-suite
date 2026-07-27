"""
views/regresion/lineal_simple.py
Módulo 1 — Regresión Lineal Simple
Suite Educativa ML · Fase 1: Regresión
"""
import streamlit as st
import numpy as np
import scipy.stats as stats

from components.dataset_loader import render_dataset_loader
from utils.model_helpers import (
    fit_ols, split_fit_ols, inferential_stats,
    compute_ss, ols_manual,
    gradient_descent_trajectory, durbin_watson,
)
from utils.plots import (
    plot_scatter_regression,
    plot_regression_bands,
    plot_anova_decomposition,
    plot_residuals_vs_fitted,
    plot_qq,
    plot_residuals_histogram,
    plot_cost_surface,
    plot_gd_cost,
    plot_gd_trajectory,
)



def render():
    # ─────────────────────────────────────────────────────────────────────────────
    # Constante de prefijo para session_state
    # ─────────────────────────────────────────────────────────────────────────────
    PFX = "rl"  # Regresión Lineal


    # ─────────────────────────────────────────────────────────────────────────────
    # Helpers de session_state
    # ─────────────────────────────────────────────────────────────────────────────
    def _data_loaded() -> bool:
        return st.session_state.get(f"{PFX}_X") is not None


    def _get() -> tuple:
        """
        Devuelve las cantidades del MODELO, referidas al conjunto de
        ENTRENAMIENTO (la muestra sobre la que se ajustó OLS):
        X_train, y_train, meta, β₀, β₁, ŷ_train, residuos_train, métricas_train.
        """
        return (
            st.session_state.get(f"{PFX}_X"),          # X_train
            st.session_state.get(f"{PFX}_y"),          # y_train
            st.session_state.get(f"{PFX}_meta", {}),
            st.session_state.get(f"{PFX}_beta0", 0.0),
            st.session_state.get(f"{PFX}_beta1", 1.0),
            st.session_state.get(f"{PFX}_y_pred"),      # ŷ_train
            st.session_state.get(f"{PFX}_residuals"),   # residuos_train
            st.session_state.get(f"{PFX}_metrics", {}), # métricas_train
        )


    def _split() -> dict:
        """
        Devuelve lo específico del esquema train/test y de la inferencia:
        X_test, y_test, metrics_test, inf (dict inferencial), X_full, y_full,
        test_size, split_seed.
        """
        return {
            "X_test": st.session_state.get(f"{PFX}_X_test"),
            "y_test": st.session_state.get(f"{PFX}_y_test"),
            "metrics_test": st.session_state.get(f"{PFX}_metrics_test", {}),
            "inf": st.session_state.get(f"{PFX}_inf", {}),
            "X_full": st.session_state.get(f"{PFX}_X_full"),
            "y_full": st.session_state.get(f"{PFX}_y_full"),
            "test_size": st.session_state.get(f"{PFX}_test_size", 0.30),
            "split_seed": st.session_state.get(f"{PFX}_split_seed", 42),
        }


    def _gate():
        """Detiene el render si no hay datos cargados."""
        if not _data_loaded():
            st.warning(
                "⚠️ Primero carga los datos en la pestaña **📊 Datos** (segunda pestaña).",
                icon="📊",
            )
            st.stop()


    # ─────────────────────────────────────────────────────────────────────────────
    # Encabezado de la página
    # ─────────────────────────────────────────────────────────────────────────────
    st.title("📈 Regresión Lineal Simple")
    st.markdown(
        "_Módulo 1 · Fase 1: Regresión · Suite Educativa ML_"
    )
    st.divider()

    # ─────────────────────────────────────────────────────────────────────────────
    # Pestañas
    # ─────────────────────────────────────────────────────────────────────────────
    TAB_LABELS = [
        "📖 Teoría",
        "📊 Datos",
        "📐 Geometría",
        "⚙️ Entrenamiento",
        "🎛️ Parámetros",
        "🔬 Diagnóstico",
        "⚠️ Limitaciones",
    ]
    tabs = st.tabs(TAB_LABELS)


    # ══════════════════════════════════════════════════════════════════════════════
    # TAB 1 — TEORÍA
    # ══════════════════════════════════════════════════════════════════════════════
    with tabs[0]:
        st.header("¿Qué es la Regresión Lineal Simple?")

        st.markdown("""
        La **Regresión Lineal Simple (RLS)** es el modelo predictivo más fundamental del 
        aprendizaje automático supervisado. Su objetivo es modelar la relación entre **una** 
        variable de entrada $x$ (predictor / feature) y una variable de salida continua $y$ 
        (respuesta / target), asumiendo que esa relación es **aproximadamente lineal**.

        Dominar este modelo no es solo aprender una fórmula — es construir la base conceptual 
        para comprender regresión múltiple, regularización, redes neuronales y GLMs.
        """)

        col_eq, col_uso = st.columns([3, 2])

        with col_eq:
            st.subheader("El Modelo")

            st.markdown("**Ecuación de predicción:**")
            st.latex(r"\hat{y}_i = \beta_0 + \beta_1 x_i")

            st.markdown("**Modelo probabilístico completo:**")
            st.latex(r"y_i = \beta_0 + \beta_1 x_i + \varepsilon_i, \quad \varepsilon_i \sim \mathcal{N}(0,\, \sigma^2)")

            st.markdown("""
            | Símbolo | Nombre | Rol |
            |---------|--------|-----|
            | $\\hat{y}_i$ | Valor predicho | Salida del modelo para la obs. $i$ |
            | $y_i$ | Valor real | Dato observado |
            | $\\beta_0$ | **Intercepto** | Valor esperado de $y$ cuando $x = 0$ |
            | $\\beta_1$ | **Pendiente** | Cambio esperado en $y$ por unidad de $x$ |
            | $\\varepsilon_i$ | Error / Residual | Variabilidad no explicada por el modelo |
            | $\\sigma^2$ | Varianza del error | Dispersión del ruido |
            """)

            st.markdown("**Residual** (error del modelo en la observación $i$):")
            st.latex(r"e_i = y_i - \hat{y}_i")

        with col_uso:
            st.subheader("¿Cuándo usar?")
            st.success("""
            **✅ Aplica cuando:**
            - La relación X → Y es aproximadamente lineal (verifica con scatter plot)
            - Necesitas **interpretabilidad** de β₁ (ej. explicar a stakeholders)
            - Tienes pocos datos y buscas un modelo parsimonioso
            - Es tu **baseline** antes de modelos complejos
            - Solo tienes un predictor relevante
            """)
            st.error("""
            **❌ No aplica cuando:**
            - La relación tiene curvatura clara (→ Polinomial)
            - Hay múltiples predictores relevantes (→ RLM)
            - La variable objetivo es binaria/categórica (→ Logística)
            - Existen interacciones complejas (→ Árboles / GBM)
            """)

        st.divider()

        # ── Supuestos de Gauss-Markov ──────────────────────────────────────────────
        st.subheader("📋 Los 5 Supuestos de Gauss-Markov")
        st.markdown("""
        Para que el estimador OLS sea el **Mejor Estimador Lineal Insesgado (BLUE — Best Linear 
        Unbiased Estimator)**, deben cumplirse los siguientes supuestos. Violaciones no impiden 
        ajustar el modelo, pero invalidan las inferencias (intervalos de confianza, p-valores).
        """)

        supuestos = [
            (
                "1️⃣ Linealidad",
                r"E[y \mid x] = \beta_0 + \beta_1 x",
                "La relación entre X e Y debe ser lineal en los parámetros. "
                "Transformaciones en X (log, raíz) son válidas — el modelo sigue siendo lineal.",
                "🔎 Diagnóstico: scatter plot X vs Y · residuales vs. ajustados",
            ),
            (
                "2️⃣ Independencia de errores",
                r"\text{Cov}(\varepsilon_i, \varepsilon_j) = 0 \quad \forall\, i \neq j",
                "Las observaciones deben ser independientes entre sí. "
                "En datos temporales o espaciales este supuesto frecuentemente se viola.",
                "🔎 Diagnóstico: Test de Durbin-Watson (DW ≈ 2 indica no autocorrelación)",
            ),
            (
                "3️⃣ Homoscedasticidad",
                r"\text{Var}(\varepsilon_i) = \sigma^2 \quad \forall\, i",
                "La varianza del error debe ser constante para todos los valores de X. "
                "Heteroscedasticidad es común cuando Y tiene escala muy amplia.",
                "🔎 Diagnóstico: gráfico Scale-Location · Test de Breusch-Pagan",
            ),
            (
                "4️⃣ Normalidad de errores",
                r"\varepsilon_i \sim \mathcal{N}(0,\, \sigma^2)",
                "Los errores deben distribuirse normalmente. Necesario para inferencia exacta "
                "(t-test de coeficientes, intervalos de confianza). Con n grande el TCL lo relaja.",
                "🔎 Diagnóstico: Q-Q plot · Test de Shapiro-Wilk",
            ),
            (
                "5️⃣ No perfecta multicolinealidad",
                r"\text{Var}(X) > 0 \quad \text{(en RLS: } X \text{ no es constante)}",
                "En RLS: X no puede ser constante (no hay variación para estimar β₁). "
                "En RLM: los predictores no pueden ser combinación lineal exacta entre sí.",
                "🔎 Diagnóstico: VIF (Variance Inflation Factor) — aplica principalmente en RLM",
            ),
        ]

        for titulo, latex_eq, descripcion, diagnostico in supuestos:
            with st.expander(titulo):
                col_a, col_b = st.columns([1, 2])
                with col_a:
                    st.latex(latex_eq)
                with col_b:
                    st.markdown(descripcion)
                    st.caption(diagnostico)

        st.divider()

        # ── Intuición geométrica ────────────────────────────────────────────────────
        st.subheader("🧠 Intuición del Aprendizaje")
        st.markdown("""
        El modelo **aprende** encontrando la recta que minimiza el error total de predicción. 
        El criterio que usa es minimizar la **Suma de Cuadrados de los Residuales (SSE)**:
        """)

        st.latex(r"""
            \min_{\beta_0,\, \beta_1} \;\text{SSE}(\beta_0, \beta_1)
            = \min_{\beta_0,\, \beta_1} \sum_{i=1}^{n} \left( y_i - \beta_0 - \beta_1 x_i \right)^2
        """)

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("""
            ¿Por qué **cuadrados** y no valores absolutos?
            - Los cuadrados penalizan más los errores grandes (preferible en muchos contextos)
            - La función resultante es **diferenciable** → solución analítica exacta
            - Los residuales negativos y positivos se compensan → el promedio es cero
            """)
        with col_b:
            st.info("""
            **Resultado clave:** La recta OLS siempre pasa por el **centroide** del dataset 
            $(\\bar{x},\\, \\bar{y})$. Esta es una propiedad geométrica fundamental del estimador.
            """)


    # ══════════════════════════════════════════════════════════════════════════════
    # TAB 2 — DATOS
    # ══════════════════════════════════════════════════════════════════════════════
    with tabs[1]:
        st.header("Exploración de Datos")
        st.markdown(
            "Selecciona una fuente de datos. El modelo se ajustará automáticamente "
            "y estará disponible en todas las demás pestañas."
        )

        X, y, meta = render_dataset_loader(key_prefix=PFX)

        if X is not None and y is not None:
            feature_name = meta.get("feature_name", "X")
            target_name = meta.get("target_name", "Y")

            # ── División Entrenamiento / Prueba ────────────────────────────────────
            st.divider()
            st.subheader("✂️ División Entrenamiento / Prueba (Train/Test Split)")
            st.markdown(
                "El modelo se ajusta **solo con el conjunto de entrenamiento**; el de "
                "**prueba** se reserva para medir el desempeño *fuera de muestra*. "
                "Comparar R² train vs. test revela el **optimismo** del ajuste in-sample — "
                "el hábito que necesitarás sí o sí al llegar a Ridge/Lasso."
            )
            cs1, cs2 = st.columns(2)
            with cs1:
                test_pct = st.slider(
                    "Tamaño del conjunto de prueba (%)", 10, 50, 30, 5,
                    key=f"{PFX}_test_pct",
                    help="Proporción de datos reservada para evaluación fuera de muestra.",
                )
            with cs2:
                split_seed = st.number_input(
                    "Semilla de la partición", 0, 9999, 42,
                    key=f"{PFX}_split_seed_in",
                    help="Fija qué observaciones caen en train vs. test (reproducibilidad).",
                )
            test_size = test_pct / 100.0

            # ── Ajustar en train + inferencia, y guardar en session_state ─────────
            D = split_fit_ols(X, y, test_size=test_size, seed=int(split_seed))
            inf = inferential_stats(D["X_train"], D["y_train"], D["beta0"], D["beta1"])

            st.session_state[f"{PFX}_X"] = D["X_train"]        # X_train
            st.session_state[f"{PFX}_y"] = D["y_train"]        # y_train
            st.session_state[f"{PFX}_X_full"] = X
            st.session_state[f"{PFX}_y_full"] = y
            st.session_state[f"{PFX}_meta"] = meta
            st.session_state[f"{PFX}_model"] = D["model"]
            st.session_state[f"{PFX}_beta0"] = D["beta0"]
            st.session_state[f"{PFX}_beta1"] = D["beta1"]
            st.session_state[f"{PFX}_y_pred"] = D["y_pred_train"]
            st.session_state[f"{PFX}_residuals"] = D["residuals_train"]
            st.session_state[f"{PFX}_metrics"] = D["metrics_train"]
            st.session_state[f"{PFX}_X_test"] = D["X_test"]
            st.session_state[f"{PFX}_y_test"] = D["y_test"]
            st.session_state[f"{PFX}_metrics_test"] = D["metrics_test"]
            st.session_state[f"{PFX}_inf"] = inf
            st.session_state[f"{PFX}_test_size"] = test_size
            st.session_state[f"{PFX}_split_seed"] = int(split_seed)

            beta0, beta1 = D["beta0"], D["beta1"]

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("n total", f"{len(X):,}")
            c2.metric("n entrenamiento", f"{D['metrics_train']['n']:,}")
            c3.metric("n prueba", f"{D['metrics_test']['n']:,}")
            c4.metric("R² train / test",
                      f"{D['metrics_train']['r2']:.3f} / {D['metrics_test']['r2']:.3f}")

            st.divider()
            st.subheader("📊 Estadísticas Descriptivas (dataset completo)")
            d1, d2, d3, d4 = st.columns(4)
            d1.metric("Media X", f"{X.mean():.3f}")
            d2.metric("Media Y", f"{y.mean():.3f}")
            d3.metric("Std X", f"{X.std():.3f}")
            d4.metric("Std Y", f"{y.std():.3f}")

            # Correlación de Pearson (sobre el dataset completo)
            r_p, p_val = stats.pearsonr(X, y)

            col_plot, col_info = st.columns([2, 1])

            with col_plot:
                # Scatter distinguiendo train (azul) vs test (naranja) con la recta de train
                fig = plot_scatter_regression(
                    D["X_train"], D["y_train"], beta0, beta1,
                    X_test=D["X_test"], y_test=D["y_test"],
                    feature_name=feature_name,
                    target_name=target_name,
                )
                st.plotly_chart(fig, width='stretch', key='pc_1')

            with col_info:
                st.subheader("Correlación de Pearson")
                st.metric("r", f"{r_p:.4f}")
                st.metric("p-valor", f"{p_val:.2e}")

                # Reencuadre: r mide FUERZA DE ASOCIACIÓN LINEAL, no idoneidad del modelo
                if abs(r_p) >= 0.70:
                    st.success("**Asociación lineal fuerte** ✅")
                elif abs(r_p) >= 0.40:
                    st.warning("**Asociación lineal moderada** ⚠️")
                else:
                    st.info("**Asociación lineal débil** ")
                st.caption(
                    "r mide solo la **fuerza de la asociación lineal**, no si el modelo "
                    "es adecuado: una relación curva fuerte puede dar r≈0, y un r alto no "
                    "garantiza especificación correcta. El juez es el gráfico de residuales."
                )

                st.markdown("---")
                st.markdown(f"**Dataset:** {meta.get('dataset_name', 'N/A')}")
                if meta.get("is_synthetic"):
                    st.info(
                        f"β₁ verdadero: **{meta['true_slope']}**  \n"
                        f"β₀ verdadero: **{meta['true_intercept']}**  \n"
                        f"σ ruido: **{meta['true_noise']}**"
                    )

            st.success(
                f"✅ Datos cargados y divididos — **{D['metrics_train']['n']:,} train / "
                f"{D['metrics_test']['n']:,} test**. Navega a las demás pestañas."
            )
        else:
            st.info("👆 Selecciona una fuente de datos arriba para comenzar.")


    # ══════════════════════════════════════════════════════════════════════════════
    # TAB 3 — GEOMETRÍA
    # ══════════════════════════════════════════════════════════════════════════════
    with tabs[2]:
        st.header("Geometría del Modelo")
        _gate()

        X, y, meta, beta0, beta1, y_pred, residuals, metrics = _get()
        feat = meta.get("feature_name", "X")
        tgt  = meta.get("target_name", "Y")

        st.markdown("""
        Explora la geometría de la regresión: cómo se posiciona la recta respecto a los datos, 
        qué son los residuales visualmente, y cómo se descompone la varianza total.
        """)

        sp = _split()
        Xte, yte, inf = sp["X_test"], sp["y_test"], sp["inf"]

        col_ctrl, col_plot = st.columns([1, 2.2])

        with col_ctrl:
            st.subheader("🎮 Controles")

            vista = st.radio(
                "Vista:",
                ["Dispersión + residuales", "Bandas (confianza/predicción)",
                 "Descomposición SST/SSR/SSE"],
                key=f"{PFX}_geo_view",
            )
            show_test = st.toggle("Mostrar puntos de prueba (test)", True,
                                  key=f"{PFX}_geo_showtest")
            Xte_p = Xte if show_test else None
            yte_p = yte if show_test else None

            b0_guess = b1_guess = None
            band_mode = None

            if vista == "Dispersión + residuales":
                show_res = st.toggle("Mostrar residuales (train)", False,
                                     help="Líneas verticales entre cada punto de train y la recta.")
                st.markdown("---")
                st.markdown("**🕹️ Modo: Adivina la Recta**")
                st.caption("Acércate a la recta OLS (ajustada en train) antes de revelarla.")
                guess_mode = st.toggle("Activar modo adivinanza", False, key=f"{PFX}_guess_mode")
                if guess_mode:
                    y_range = float(y.max() - y.min())
                    x_range = float(X.max() - X.min())
                    max_slope = y_range / (x_range + 1e-10) * 2.5
                    b0_guess = st.slider(
                        "Tu β₀ (intercepto)",
                        float(y.min() - y_range * 0.5),
                        float(y.max() + y_range * 0.5),
                        float(y.mean()), key=f"{PFX}_b0g",
                    )
                    b1_guess = st.slider(
                        "Tu β₁ (pendiente)", -max_slope, max_slope, 0.0, key=f"{PFX}_b1g",
                    )
                    y_guess = b0_guess + b1_guess * X
                    mse_guess = float(np.mean((y - y_guess) ** 2))
                    mse_opt   = float(np.mean((y - y_pred) ** 2))
                    pct_worse = (mse_guess - mse_opt) / (mse_opt + 1e-10) * 100
                    st.metric("Tu MSE (train)", f"{mse_guess:.4f}")
                    st.metric("MSE Óptimo OLS (train)", f"{mse_opt:.4f}")
                    if pct_worse < 3:
                        st.success("🏆 ¡Dentro del 3% del óptimo!")
                    elif pct_worse < 15:
                        st.warning(f"📍 {pct_worse:.1f}% sobre el óptimo.")
                    else:
                        st.error(f"📍 {pct_worse:.1f}% sobre el óptimo.")
            else:
                show_res = False

            if vista == "Bandas (confianza/predicción)":
                band_choice = st.radio(
                    "Banda a mostrar:",
                    ["Ambas", "Confianza (media)", "Predicción (individual)"],
                    key=f"{PFX}_band_choice",
                )
                band_mode = {"Ambas": "both",
                             "Confianza (media)": "confidence",
                             "Predicción (individual)": "prediction"}[band_choice]

            st.markdown("---")
            st.markdown("**Recta OLS (ajustada en train):**")
            st.latex(rf"\hat{{y}} = {beta0:.4f} + {beta1:.4f} \cdot x")
            st.caption(f"Centroide de train: (x̄={X.mean():.3f}, ȳ={y.mean():.3f})")

        with col_plot:
            if vista == "Descomposición SST/SSR/SSE":
                fig = plot_anova_decomposition(X, y, beta0, beta1, feat, tgt)
            elif vista == "Bandas (confianza/predicción)":
                if inf.get("valid", False):
                    fig = plot_regression_bands(
                        X, y, beta0, beta1, inf, band=band_mode,
                        X_test=Xte_p, y_test=yte_p,
                        feature_name=feat, target_name=tgt,
                    )
                else:
                    st.warning("No hay suficientes datos de entrenamiento para estimar las bandas.")
                    fig = plot_scatter_regression(X, y, beta0, beta1,
                                                  X_test=Xte_p, y_test=yte_p,
                                                  feature_name=feat, target_name=tgt)
            else:
                fig = plot_scatter_regression(
                    X, y, beta0, beta1,
                    show_residuals=show_res,
                    beta0_manual=b0_guess, beta1_manual=b1_guess,
                    X_test=Xte_p, y_test=yte_p,
                    feature_name=feat, target_name=tgt,
                )
            st.plotly_chart(fig, width='stretch', key='pc_2')

        # ── Contenido dependiente de la vista ──────────────────────────────────
        if vista == "Descomposición SST/SSR/SSE":
            st.markdown("### Descomposición de la Varianza (train)")
            ss = compute_ss(y, y_pred)
            c1, c2, c3 = st.columns(3)
            c1.metric("SST (Variación Total)", f"{ss['SST']:,.2f}",
                      help="Σ(yᵢ − ȳ)² — Variación total de Y respecto a su media.")
            c2.metric("SSR (Variación Explicada)", f"{ss['SSR']:,.2f}",
                      help="Σ(ŷᵢ − ȳ)² — Lo que el modelo logra explicar.")
            c3.metric("SSE (Error Residual)", f"{ss['SSE']:,.2f}",
                      help="Σ(yᵢ − ŷᵢ)² — Lo que el modelo no logra explicar.")
            st.markdown("**R² desde la descomposición:**")
            st.latex(r"R^2 = \frac{SSR}{SST} = 1 - \frac{SSE}{SST}")
            r2_calc = ss["SSR"] / (ss["SST"] + 1e-10)
            st.markdown(
                f"$R^2 = {ss['SSR']:,.2f} / {ss['SST']:,.2f} = "
                f"\\mathbf{{{r2_calc:.4f}}}$"
            )

        elif vista == "Bandas (confianza/predicción)":
            st.markdown("### Confianza vs. Predicción — ¿por qué son distintas?")
            cA, cB = st.columns(2)
            with cA:
                st.markdown("**Banda de confianza (para la media E[y|x])**")
                st.latex(r"\hat{y}_0 \pm t_{\text{crit}}\,\hat{\sigma}\sqrt{\tfrac{1}{n} + \tfrac{(x_0-\bar{x})^2}{S_{XX}}}")
                st.caption("Cuán bien conocemos la recta *promedio*. Se encoge con más datos.")
            with cB:
                st.markdown("**Banda de predicción (para una obs. nueva)**")
                st.latex(r"\hat{y}_0 \pm t_{\text{crit}}\,\hat{\sigma}\sqrt{1 + \tfrac{1}{n} + \tfrac{(x_0-\bar{x})^2}{S_{XX}}}")
                st.caption("Añade el **1** = ruido irreducible de un dato individual. Nunca se encoge bajo σ̂.")
            st.info(
                "Ambas son **mínimas en x̄** y se abren hacia los extremos (mayor *leverage*). "
                "La de predicción siempre contiene a la de confianza: predecir un individuo es "
                "intrínsecamente más incierto que estimar la media."
            )


    # ══════════════════════════════════════════════════════════════════════════════
    # TAB 4 — ENTRENAMIENTO
    # ══════════════════════════════════════════════════════════════════════════════
    with tabs[3]:
        st.header("¿Cómo Aprende el Modelo?")
        _gate()

        X, y, meta, beta0, beta1, y_pred, residuals, metrics = _get()

        subtab_ols, subtab_gd = st.tabs([
            "📐 Solución Analítica (OLS)",
            "📉 Descenso del Gradiente",
        ])

        # ── OLS ───────────────────────────────────────────────────────────────────
        with subtab_ols:
            st.subheader("Mínimos Cuadrados Ordinarios — Solución Cerrada")
            st.markdown("""
            La Regresión Lineal Simple tiene una ventaja única: su solución óptima puede calcularse 
            **directamente con una fórmula cerrada**, sin necesidad de iterar. Esto se debe a que 
            la función de costo (SSE) es una parábola convexa con un único mínimo global.
            """)

            st.markdown("**Paso 1 — Definir la función de costo:**")
            st.latex(r"""
                J(\beta_0, \beta_1) 
                = \text{SSE} 
                = \sum_{i=1}^{n} \left( y_i - \beta_0 - \beta_1 x_i \right)^2
            """)

            st.markdown("**Paso 2 — Derivar e igualar a cero (condición de primer orden):**")
            col_a, col_b = st.columns(2)
            with col_a:
                st.latex(r"""
                    \frac{\partial J}{\partial \beta_0} = 0 
                    \;\Rightarrow\; 
                    \beta_0 = \bar{y} - \beta_1 \bar{x}
                """)
            with col_b:
                st.latex(r"""
                    \frac{\partial J}{\partial \beta_1} = 0 
                    \;\Rightarrow\; 
                    \beta_1 = \frac{\sum_{i}(x_i - \bar{x})(y_i - \bar{y})}{\sum_{i}(x_i - \bar{x})^2}
                """)

            st.markdown("**Paso 3 — Forma compacta con notación estadística:**")
            st.latex(r"""
                \beta_1 = \frac{S_{XY}}{S_{XX}} = \frac{\widehat{Cov}(X,Y)}{\widehat{Var}(X)}
                \qquad
                \beta_0 = \bar{y} - \beta_1 \bar{x}
            """)

            st.info(
                "💡 **Propiedad importante:** La recta OLS siempre pasa por el centroide "
                "$(\\bar{x}, \\bar{y})$ del dataset. Puedes verificarlo: "
                f"β₀ + β₁·x̄ = {beta0:.4f} + {beta1:.4f}·{X.mean():.4f} = "
                f"{beta0 + beta1 * X.mean():.4f} ≈ ȳ = {y.mean():.4f}"
            )

            st.divider()
            st.subheader("🔢 Verificación Numérica con tus Datos")
            st.markdown(
                "Calculamos β₁ y β₀ manualmente con las fórmulas y comparamos con scikit-learn:"
            )

            Sxy, Sxx, b1_manual, b0_manual = ols_manual(X, y)

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("$S_{XY}$", f"{Sxy:,.4f}", help="Σ(xᵢ−x̄)(yᵢ−ȳ)")
            c2.metric("$S_{XX}$", f"{Sxx:,.4f}", help="Σ(xᵢ−x̄)²")
            c3.metric("β₁ manual", f"{b1_manual:.6f}")
            c4.metric("β₁ sklearn", f"{beta1:.6f}")

            diff = abs(b1_manual - beta1)
            if diff < 1e-8:
                st.success(
                    f"✅ Resultados idénticos (diferencia numérica: {diff:.2e})  \n"
                    f"β₀ = {b0_manual:.6f} · β₁ = {b1_manual:.6f}"
                )

            with st.expander("📐 Forma Matricial — Álgebra Lineal"):
                st.markdown("""
                En notación matricial el sistema se expresa como $\\mathbf{y} = \\mathbf{X}\\boldsymbol{\\beta} + \\boldsymbol{\\varepsilon}$ 
                donde $\\mathbf{X}$ es la **matriz de diseño** (primera columna = unos para el intercepto):
                """)
                st.latex(r"""
                    \mathbf{X} = \begin{bmatrix} 1 & x_1 \\ 1 & x_2 \\ \vdots & \vdots \\ 1 & x_n \end{bmatrix},
                    \quad
                    \boldsymbol{\beta} = \begin{bmatrix} \beta_0 \\ \beta_1 \end{bmatrix}
                """)
                st.markdown("La solución OLS general (válida para cualquier número de predictores):")
                st.latex(r"""
                    \hat{\boldsymbol{\beta}} = (\mathbf{X}^\top \mathbf{X})^{-1} \mathbf{X}^\top \mathbf{y}
                """)
                st.markdown("""
                Esta ecuación normal es la **base de toda regresión lineal** — en RLS, RLM, y con 
                transformaciones polinomiales. La inversión de $\\mathbf{X}^\\top\\mathbf{X}$ es el 
                cuello de botella computacional con muchos predictores (por eso GD escala mejor).
                """)

        # ── Gradient Descent ──────────────────────────────────────────────────────
        with subtab_gd:
            st.subheader("Descenso del Gradiente (Gradient Descent)")
            st.markdown("""
            Aunque OLS tiene solución cerrada, el **Gradient Descent (GD)** es el motor de 
            optimización universal en ML — redes neuronales, SVM, XGBoost y casi todos los modelos 
            modernos lo usan en alguna forma.

            La idea: moverse iterativamente en la dirección opuesta al gradiente de $J$.
            """)
            st.latex(r"""
                \beta_j^{(t+1)} = \beta_j^{(t)} - \alpha \cdot \frac{\partial J}{\partial \beta_j}
            """)
            st.markdown(
                "donde $\\alpha$ es el **learning rate** (hiperparámetro de optimización). "
                "Para la RLS, los gradientes son:"
            )

            col_a, col_b = st.columns(2)
            with col_a:
                st.latex(r"""
                    \frac{\partial J}{\partial \beta_0} = 
                    -\frac{2}{n}\sum_{i=1}^n (y_i - \hat{y}_i)
                """)
            with col_b:
                st.latex(r"""
                    \frac{\partial J}{\partial \beta_1} = 
                    -\frac{2}{n}\sum_{i=1}^n (y_i - \hat{y}_i)\, x_i
                """)

            st.divider()

            col_ctrl, col_plt = st.columns([1, 2.2])

            with col_ctrl:
                lr = st.select_slider(
                    "Learning rate α",
                    options=[0.001, 0.005, 0.01, 0.05, 0.1, 0.3, 0.5],
                    value=0.05,
                    key=f"{PFX}_lr",
                    help="Muy pequeño → convergencia lenta. Muy grande → puede diverger.",
                )
                n_iter = st.slider(
                    "Iteraciones", 10, 600, 150, 10,
                    key=f"{PFX}_niter",
                )
                show_traj = st.toggle(
                    "Superponer trayectoria sobre superficie de costo",
                    True,
                    key=f"{PFX}_show_traj",
                )
                st.caption(
                    "⚠️ Los datos se normalizan internamente para estabilidad numérica. "
                    "Los valores de β en estas gráficas corresponden al espacio normalizado."
                )

            with col_plt:
                history = gradient_descent_trajectory(X, y, lr, n_iter)
                fig_cost = plot_gd_cost(history)
                st.plotly_chart(fig_cost, width='stretch', key='pc_3')

            st.markdown("### Superficie de Costo $J(\\beta_0, \\beta_1)$")
            st.markdown("""
            La superficie de costo de la regresión lineal es un **paraboloide convexo** — 
            garantía de que el mínimo global es único y que GD siempre converge 
            (con un learning rate adecuado).
            """)

            with st.spinner("Calculando superficie de costo…"):
                if show_traj:
                    fig_surf = plot_gd_trajectory(history, X, y, n_points=45)
                else:
                    fig_surf = plot_cost_surface(X, y, n_points=45)
            st.plotly_chart(fig_surf, width='stretch', key='pc_4')

            # Resumen convergencia
            final = history[-1]
            init_cost = history[0]["cost"]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Costo inicial", f"{init_cost:.6f}")
            c2.metric("Costo final", f"{final['cost']:.6f}")
            c3.metric("Reducción", f"{(1 - final['cost']/init_cost)*100:.1f}%")
            c4.metric("α usado", lr)

            with st.expander("📖 Variantes del Gradient Descent"):
                st.markdown("""
                | Variante | Descripción | Trade-off |
                |----------|-------------|-----------|
                | **Batch GD** | Usa todos los datos en cada paso | Estable pero lento con n grande |
                | **Stochastic GD (SGD)** | Usa 1 obs. por paso | Rápido, ruidoso, puede escapar mínimos locales |
                | **Mini-batch GD** | Usa un subconjunto (batch_size) | Balance entre los dos anteriores |
                | **Adam / RMSprop** | Adaptan α por parámetro | Estándar en Deep Learning |

                En `sklearn.LinearRegression` se usa la **solución analítica OLS**, no GD.  
                Para GD explícito en regresión lineal: `sklearn.linear_model.SGDRegressor`.
                """)


    # ══════════════════════════════════════════════════════════════════════════════
    # TAB 5 — PARÁMETROS E HIPERPARÁMETROS
    # ══════════════════════════════════════════════════════════════════════════════
    with tabs[4]:
        st.header("Parámetros e Hiperparámetros")
        _gate()

        X, y, meta, beta0, beta1, y_pred, residuals, metrics = _get()
        feat = meta.get("feature_name", "X")
        tgt  = meta.get("target_name", "Y")
        inf = _split()["inf"]

        col_izq, col_der = st.columns(2)

        with col_izq:
            st.subheader("🔑 Diferencia Fundamental")
            with st.container(border=True):
                st.markdown("""
                **Parámetros** — aprendidos automáticamente de los datos:
                - Son el **output** del proceso de entrenamiento
                - Cambian con cada dataset
                - El científico de datos **no los elige**: el algoritmo los estima

                **Hiperparámetros** — configurados por el científico de datos:
                - Controlan **cómo** aprende el modelo
                - Se definen **antes** del entrenamiento
                - Se optimizan con Grid Search, Random Search o Bayesian Optimization
                """)

            st.subheader("📊 Parámetros Aprendidos")
            c1, c2 = st.columns(2)
            c1.metric("β₀ (Intercepto)", f"{beta0:.5f}")
            c2.metric("β₁ (Pendiente)", f"{beta1:.5f}")

            st.latex(rf"\hat{{y}} = {beta0:.4f} + {beta1:.4f} \cdot x")

            # Interpretación en contexto
            direction = "**aumenta**" if beta1 > 0 else "**disminuye**"
            st.markdown("**Interpretación en lenguaje natural:**")
            st.info(
                f"Por cada unidad que aumenta **{feat}**, "
                f"el valor de **{tgt}** {direction} en **{abs(beta1):.4f}** unidades (en promedio).  \n"
                f"Cuando {feat} = 0, el modelo predice **{tgt}** = {beta0:.4f}."
            )

            # ── Lazo inferencial: SE, t, p-valor, IC ──────────────────────────
            st.markdown("---")
            st.subheader("🎯 Inferencia sobre los Coeficientes")
            if inf.get("valid", False):
                def _fp(p):  # formato de p-valor
                    return "<0.001" if p < 1e-3 else f"{p:.4f}"
                conf_pct = int(round(inf["conf_level"] * 100))
                st.caption(
                    f"Estimado sobre el conjunto de **entrenamiento** (n={inf['n']}, "
                    f"df = n−2 = {inf['df']}). Error estándar residual σ̂ = {inf['sigma']:.4f}."
                )
                st.markdown(
                    f"| Coef. | Estimado | Error estándar | t (df={inf['df']}) | p-valor | IC {conf_pct}% |\n"
                    f"|---|---|---|---|---|---|\n"
                    f"| **β₀** | {beta0:.4f} | {inf['se_b0']:.4f} | {inf['t_b0']:.3f} | {_fp(inf['p_b0'])} | "
                    f"[{inf['ci_b0'][0]:.4f}, {inf['ci_b0'][1]:.4f}] |\n"
                    f"| **β₁** | {beta1:.4f} | {inf['se_b1']:.4f} | {inf['t_b1']:.3f} | {_fp(inf['p_b1'])} | "
                    f"[{inf['ci_b1'][0]:.4f}, {inf['ci_b1'][1]:.4f}] |"
                )
                sig = inf["p_b1"] < (1 - inf["conf_level"])
                ci_excl_0 = not (inf["ci_b1"][0] <= 0 <= inf["ci_b1"][1])
                if sig and ci_excl_0:
                    st.success(
                        f"**β₁ es estadísticamente significativo** (p={_fp(inf['p_b1'])} < "
                        f"{1-inf['conf_level']:.2f}); el IC {conf_pct}% **no contiene 0**, así que "
                        f"la evidencia respalda una relación lineal real entre {feat} y {tgt}."
                    )
                else:
                    st.warning(
                        f"**β₁ no alcanza significancia** al {conf_pct}%: el IC contiene 0. "
                        f"No hay evidencia suficiente de relación lineal (revisa n, ruido o especificación)."
                    )
                with st.expander("📐 ¿De dónde salen estos números?"):
                    st.markdown("Bajo Gauss-Markov + normalidad de los errores:")
                    st.latex(r"\hat{\sigma}^2 = \frac{\text{SSE}}{n-2}, \qquad "
                             r"\text{SE}(\beta_1) = \sqrt{\frac{\hat{\sigma}^2}{S_{XX}}}, \qquad "
                             r"\text{SE}(\beta_0) = \sqrt{\hat{\sigma}^2\!\left(\tfrac{1}{n} + \tfrac{\bar{x}^2}{S_{XX}}\right)}")
                    st.latex(r"t_j = \frac{\beta_j}{\text{SE}(\beta_j)} \sim t_{n-2}, \qquad "
                             r"\text{IC} = \beta_j \pm t_{\text{crit}}\cdot \text{SE}(\beta_j)")
                    st.markdown(
                        "El **p-valor** es bilateral: probabilidad de observar un |t| tan extremo "
                        "como el actual si en realidad βⱼ = 0. Aquí es donde los supuestos de la "
                        "pestaña Teoría **rinden**: sin normalidad (o n grande + TCL) estos "
                        "IC y p-valores no serían válidos."
                    )
            else:
                st.info(
                    "La inferencia requiere al menos 3 observaciones de entrenamiento y "
                    "variación en X (S_XX > 0). Aumenta n o reduce el tamaño de prueba."
                )

            if meta.get("is_synthetic"):
                st.markdown("**Comparación con valores verdaderos:**")
                err_b1 = abs(beta1 - meta["true_slope"])
                err_b0 = abs(beta0 - meta["true_intercept"])
                c1, c2 = st.columns(2)
                c1.metric("β₁ estimado vs. real",
                          f"{beta1:.4f}",
                          delta=f"{beta1 - meta['true_slope']:.4f}",
                          delta_color="inverse")
                c2.metric("β₀ estimado vs. real",
                          f"{beta0:.4f}",
                          delta=f"{beta0 - meta['true_intercept']:.4f}",
                          delta_color="inverse")
                st.caption(
                    f"Con más datos y menos ruido, los estimadores convergen a los valores verdaderos "
                    f"(consistencia del estimador OLS)."
                )

        with col_der:
            st.subheader("🎛️ Hiperparámetros de `LinearRegression`")
            st.markdown("Experimenta con los hiperparámetros y observa el impacto:")

            fit_intercept = st.toggle(
                "`fit_intercept`",
                value=True,
                key=f"{PFX}_fit_int",
                help="Si False, fuerza β₀ = 0 (recta pasa por el origen). Raramente correcto.",
            )
            positive = st.toggle(
                "`positive` (coeficientes ≥ 0)",
                value=False,
                key=f"{PFX}_positive",
                help="Restringe β₁ ≥ 0. Útil en dominios donde solo tiene sentido relación positiva.",
            )

            from sklearn.linear_model import LinearRegression as LR
            model_exp = LR(fit_intercept=fit_intercept, positive=positive)
            model_exp.fit(X.reshape(-1, 1), y)
            yp_exp = model_exp.predict(X.reshape(-1, 1))
            b0_exp = float(model_exp.intercept_) if fit_intercept else 0.0
            b1_exp = float(model_exp.coef_[0])
            from sklearn.metrics import r2_score as r2s
            r2_exp = float(r2s(y, yp_exp))

            st.markdown("**Impacto en tiempo real:**")
            c1, c2, c3 = st.columns(3)
            c1.metric("β₀", f"{b0_exp:.4f}", delta=f"{b0_exp - beta0:.4f}")
            c2.metric("β₁", f"{b1_exp:.4f}", delta=f"{b1_exp - beta1:.4f}")
            c3.metric("R²", f"{r2_exp:.4f}", delta=f"{r2_exp - metrics['r2']:.4f}")

            fig_exp = plot_scatter_regression(
                X, y, b0_exp, b1_exp,
                beta0_manual=beta0, beta1_manual=beta1,
                feature_name=feat, target_name=tgt,
            )
            st.plotly_chart(fig_exp, width='stretch', key='pc_5')
            st.caption("Rojo = recta con hiperparámetros actuales · Verde = recta OLS original")

            with st.expander("📋 Todos los hiperparámetros de `LinearRegression`"):
                st.markdown("""
                | Hiperparámetro | Tipo | Default | Descripción |
                |----------------|------|---------|-------------|
                | `fit_intercept` | bool | `True` | Estimar β₀. Si `False`, asume datos centrados. |
                | `copy_X` | bool | `True` | Copiar X antes de ajustar (protege array original). |
                | `n_jobs` | int/None | `None` | Paralelismo (útil solo en RLM con muchos predictores). |
                | `positive` | bool | `False` | Forzar coeficientes ≥ 0 (NNLS solver). |

                ⚠️ `LinearRegression` tiene **muy pocos hiperparámetros** porque OLS es un estimador 
                determinista — no hay regularización ni iteraciones que configurar.  
                Compare con `Ridge` (λ), `Lasso` (λ), o `SGDRegressor` (lr, epochs, etc.)
                """)


    # ══════════════════════════════════════════════════════════════════════════════
    # TAB 6 — DIAGNÓSTICO
    # ══════════════════════════════════════════════════════════════════════════════
    with tabs[5]:
        st.header("Diagnóstico del Modelo")
        _gate()

        X, y, meta, beta0, beta1, y_pred, residuals, metrics = _get()
        sp = _split()
        metrics_test = sp["metrics_test"]

        # ── Métricas ──────────────────────────────────────────────────────────────
        st.subheader("📊 Métricas de Desempeño (entrenamiento)")

        def _r2_label(r2):
            if r2 > 0.90: return "🟢", "Excelente (>0.90)"
            if r2 > 0.70: return "🟡", "Aceptable (0.70–0.90)"
            if r2 > 0.50: return "🟠", "Débil (0.50–0.70)"
            return "🔴", "Pobre (<0.50)"

        icon_r2, lbl_r2 = _r2_label(metrics["r2"])

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("R² (train)", f"{metrics['r2']:.4f}")
            st.markdown(f"{icon_r2} {lbl_r2}")
        with c2:
            st.metric("MSE (train)", f"{metrics['mse']:.4f}")
            st.caption("Promedio de (yᵢ − ŷᵢ)². Penaliza errores grandes.")
        with c3:
            st.metric("RMSE (train)", f"{metrics['rmse']:.4f}")
            st.caption("√MSE — mismas unidades que Y.")
        with c4:
            st.metric("MAE (train)", f"{metrics['mae']:.4f}")
            st.caption("Promedio de |yᵢ − ŷᵢ|. Robusto a outliers.")

        # ── Generalización: train vs test ─────────────────────────────────────────
        st.markdown("##### 🔀 Generalización — Entrenamiento vs. Prueba")
        with st.container(border=True):
            if metrics_test:
                gap_r2 = metrics_test["r2"] - metrics["r2"]
                gap_rmse = metrics_test["rmse"] - metrics["rmse"]
                g1, g2, g3, g4 = st.columns(4)
                g1.metric("R² train", f"{metrics['r2']:.4f}")
                g2.metric("R² test", f"{metrics_test['r2']:.4f}", delta=f"{gap_r2:+.4f}")
                g3.metric("RMSE train", f"{metrics['rmse']:.4f}")
                g4.metric("RMSE test", f"{metrics_test['rmse']:.4f}", delta=f"{gap_rmse:+.4f}",
                          delta_color="inverse")

                # Interpretación de la brecha
                rel_drop = (metrics["r2"] - metrics_test["r2"]) / (abs(metrics["r2"]) + 1e-9)
                if metrics_test["r2"] < metrics["r2"] - 0.15 and rel_drop > 0.15:
                    st.warning(
                        "⚠️ **R² test bastante por debajo de train** → señal de **sobreajuste** "
                        "o de una partición desfavorable (prueba otra semilla de split)."
                    )
                else:
                    st.success(
                        "✅ **R² test ≈ R² train** → el modelo **generaliza** bien fuera de muestra."
                    )
                st.caption(
                    "En RLS con **un solo predictor** el sobreajuste es raro, así que la brecha "
                    "suele ser pequeña — pero el hábito de mirarla es el que importa: con muchos "
                    "features (Ridge/Lasso, M2–M3) esta brecha se vuelve la métrica central."
                )
            else:
                st.info("Vuelve a la pestaña 📊 Datos para generar la partición train/test.")

        with st.expander("📖 Guía de interpretación de métricas"):
            st.markdown(f"""
            | Métrica | Fórmula | Rango | Cuándo usarla |
            |---------|---------|-------|---------------|
            | **R²** | $1 - SSE/SST$ | [−∞, 1] | Evaluar fit global, comparar modelos |
            | **MSE** | $\\frac{{1}}{{n}}\\sum(y_i-\\hat{{y}}_i)^2$ | [0, ∞) | Optimización (diferenciable) |
            | **RMSE** | $\\sqrt{{MSE}}$ | [0, ∞) | Reportar en unidades originales |
            | **MAE** | $\\frac{{1}}{{n}}\\sum|y_i-\\hat{{y}}_i|$ | [0, ∞) | Datasets con outliers frecuentes |

            **Sobre R²:**  
            - R²=1 → predicción perfecta (sospechoso: posible data leakage)  
            - R²=0 → el modelo equivale a predecir siempre ȳ  
            - R²<0 → el modelo es peor que la media (grave)  
            - **R² en train es siempre optimista** → por eso reportamos también R² test arriba

            **Baseline mínimo:** superar R² = 0 y RMSE < std(Y_train)={y.std():.4f}.
            RMSE train actual: {metrics['rmse']:.4f} {'✅' if metrics['rmse'] < y.std() else '❌ — no supera el baseline'}
            """)

        st.divider()

        # ── Gráficos de diagnóstico (sobre residuos de entrenamiento) ─────────────
        st.subheader("🔬 Gráficos de Diagnóstico")
        st.caption("Todos los diagnósticos se calculan sobre los **residuos de entrenamiento** "
                   "(la muestra sobre la que se ajustó el modelo).")

        col_a, col_b = st.columns(2)

        with col_a:
            fig_qq = plot_qq(residuals)
            st.plotly_chart(fig_qq, width='stretch', key='pc_7')
            st.caption("🎯 **Diagnóstico primario de normalidad** — más fiable que el test de Shapiro.")
            with st.expander("¿Cómo interpretar este gráfico?"):
                st.markdown("""
                **Patrón ideal:** los puntos siguen la diagonal (cuantiles teóricos ≈ observados).

                **Señales de alerta:**
                - **Colas pesadas (S)** → distribución leptocúrtica (más outliers de lo esperado).
                - **Curvatura** → asimetría de los residuales.
                - **Puntos extremos alejados** → outliers que afectan la inferencia.

                Con muestras grandes el Q-Q es preferible al test de Shapiro, que rechaza
                desviaciones triviales por exceso de potencia.
                """)

        with col_b:
            fig_rv = plot_residuals_vs_fitted(y_pred, residuals)
            st.plotly_chart(fig_rv, width='stretch', key='pc_6')
            st.caption("Diagnóstico clave de **especificación** (linealidad) y **homoscedasticidad**.")
            with st.expander("¿Cómo interpretar este gráfico?"):
                st.markdown("""
                **Patrón ideal:** nube aleatoria alrededor de cero (sin estructura).

                **Señales de alerta:**
                - **U o arco** → no linealidad. El modelo está mal especificado.
                - **Embudo** → heteroscedasticidad. Varianza del error no constante.
                - **Puntos muy alejados** → outliers influyentes.
                """)

        col_c, col_d = st.columns(2)

        with col_c:
            fig_hist = plot_residuals_histogram(residuals)
            st.plotly_chart(fig_hist, width='stretch', key='pc_8')

        with col_d:
            st.subheader("🚦 Semáforo de Supuestos")

            temporal = st.checkbox(
                "¿Datos con orden temporal/secuencial?",
                value=False, key=f"{PFX}_temporal",
                help="La autocorrelación (Durbin-Watson) solo tiene sentido si las observaciones "
                     "tienen un orden natural (serie de tiempo o secuencia espacial).",
            )

            # Normalidad: muestra ALEATORIA (no head) y matiz de n grande
            res = np.asarray(residuals)
            n_res = len(res)
            n_sw = min(5000, n_res)
            if n_res >= 3:
                if n_res > n_sw:
                    rng_sw = np.random.default_rng(0)
                    sample_sw = res[rng_sw.choice(n_res, n_sw, replace=False)]
                else:
                    sample_sw = res
                sw_stat, sw_p = stats.shapiro(sample_sw)
            else:
                sw_stat, sw_p = 1.0, 1.0
            large_n = n_res > 300

            dw = durbin_watson(res)
            corr_hetero, _ = stats.pearsonr(y_pred, np.abs(res))
            rmse_lt_std = metrics["rmse"] < y.std()

            norm_detail = f"Shapiro-Wilk: W={sw_stat:.4f}, p={sw_p:.4f}"
            if n_res > n_sw:
                norm_detail += f" · muestra aleatoria de {n_sw}/{n_res}"

            checks = [
                (
                    "Normalidad (secundario al Q-Q)",
                    sw_p > 0.05,
                    norm_detail,
                    ("El **Q-Q plot es el veredicto primario**. Con n grande Shapiro sobre-rechaza "
                     "desviaciones triviales" + (" — probablemente el caso aquí (n>300)." if large_n
                     else ".")),
                ),
                (
                    "Homoscedasticidad (heurística)",
                    abs(corr_hetero) < 0.30,
                    f"|corr(|e|, ŷ)| = {abs(corr_hetero):.3f}",
                    "Heurística informal, no un test formal. Para un contraste propio usa "
                    "Breusch-Pagan (`statsmodels.stats.diagnostic.het_breuschpagan`).",
                ),
                (
                    "Modelo supera baseline",
                    rmse_lt_std,
                    f"RMSE_train={metrics['rmse']:.4f} vs std(Y)={y.std():.4f}",
                    "Si RMSE ≥ std(Y), predecir siempre ȳ sería igual o mejor.",
                ),
            ]

            if temporal:
                checks.insert(1, (
                    "No autocorrelación (Durbin-Watson)",
                    1.5 < dw < 2.5,
                    f"DW = {dw:.3f}  (ideal ≈ 2.0)",
                    "DW<1.5 → autocorr. positiva; DW>2.5 → negativa. Válido porque marcaste "
                    "que los datos tienen orden temporal.",
                ))

            for nombre, passed, detalle, explicacion in checks:
                if passed:
                    st.success(f"✅ **{nombre}**  \n{detalle}")
                else:
                    st.error(f"❌ **{nombre}**  \n{detalle}")
                with st.expander("ℹ️ ¿Qué significa?", expanded=False):
                    st.caption(explicacion)

            if not temporal:
                st.info(
                    "ℹ️ **Independencia:** no se evalúa Durbin-Watson porque no marcaste orden "
                    "temporal. En un **corte transversal** (filas sin orden natural) la "
                    "independencia depende del **diseño muestral**, no de la autocorrelación de "
                    "residuos — DW ahí no aplica."
                )

        st.divider()

        # ── Predicciones vs reales ─────────────────────────────────────────────────
        st.subheader("📋 Tabla de Predicciones (primeras 20 obs. de entrenamiento)")
        df_pred = st.dataframe(
            {
                meta.get("feature_name", "X"): X[:20].round(4),
                meta.get("target_name", "Y") + " (real)": y[:20].round(4),
                "ŷ (predicho)": y_pred[:20].round(4),
                "Residual eᵢ": residuals[:20].round(4),
                "|eᵢ| / ȳ (%)": (np.abs(residuals[:20]) / (y.mean() + 1e-10) * 100).round(2),
            },
            width='stretch',
        )


    # ══════════════════════════════════════════════════════════════════════════════
    # TAB 7 — LIMITACIONES Y MEJORES PRÁCTICAS
    # ══════════════════════════════════════════════════════════════════════════════
    with tabs[6]:
        st.header("Limitaciones y Mejores Prácticas")
        _gate()

        X, y, meta, beta0, beta1, y_pred, residuals, metrics = _get()
        feat = meta.get("feature_name", "X")
        tgt  = meta.get("target_name", "Y")
        sp = _split()

        st.markdown("""
        La Regresión Lineal Simple es poderosa pero tiene límites bien definidos.
        Los siguientes experimentos te muestran dónde y cómo falla.
        """)

        lim_tab1, lim_tab2, lim_tab3, lim_tab4 = st.tabs([
            "🔊 Efecto del Ruido",
            "📍 Efecto de Outliers",
            "📐 No Linealidad",
            "📋 Checklist",
        ])

        # ── Efecto del Ruido ──────────────────────────────────────────────────────
        with lim_tab1:
            st.subheader("¿Qué pasa cuando aumenta el ruido?")
            st.markdown("""
            El ruido (varianza del error $\\sigma^2$) limita cuánto puede explicar el modelo. 
            A mayor ruido, menor R² — **no por culpa del modelo**, sino por la naturaleza del fenómeno.
            """)

            if not meta.get("is_synthetic"):
                st.info(
                    "💡 Este experimento es más ilustrativo con **datos sintéticos**. "
                    "Ve a la pestaña 📊 Datos y selecciona 'Sintético' para ver el efecto completo."
                )

            from utils.data_generators import generate_synthetic_regression as gsr

            col_c, col_p = st.columns([1, 2])
            with col_c:
                if meta.get("is_synthetic"):
                    base_noise = meta.get("true_noise", 2.0)
                    noise_exp = st.slider(
                        "Nivel de ruido σ", 0.05, 20.0, base_noise, 0.05,
                        key=f"{PFX}_noise_exp",
                    )
                    X_e, y_e = gsr(
                        len(X),
                        meta["true_slope"],
                        meta["true_intercept"],
                        noise_exp,
                    )
                else:
                    noise_exp = st.slider(
                        "Ruido adicional σ", 0.0, float(y.std() * 3), 0.0, 0.05,
                        key=f"{PFX}_noise_exp_cls",
                    )
                    rng = np.random.default_rng(42)
                    X_e = X.copy()
                    y_e = y + rng.normal(0, noise_exp, len(y))

                # Split para exhibir R² train vs test bajo este nivel de ruido
                De = split_fit_ols(X_e, y_e, test_size=sp["test_size"],
                                   seed=int(sp["split_seed"]))
                b0_e, b1_e = De["beta0"], De["beta1"]
                st.metric("R² train", f"{De['metrics_train']['r2']:.4f}")
                st.metric("R² test", f"{De['metrics_test']['r2']:.4f}",
                          delta=f"{De['metrics_test']['r2'] - De['metrics_train']['r2']:+.4f}")
                st.caption("Al subir σ, ambos R² caen juntos: es ruido irreducible, no sobreajuste.")

            with col_p:
                fig_n = plot_scatter_regression(
                    De["X_train"], De["y_train"], b0_e, b1_e, show_residuals=True,
                    X_test=De["X_test"], y_test=De["y_test"],
                    feature_name=feat, target_name=tgt,
                )
                st.plotly_chart(fig_n, width='stretch', key='pc_9')

            st.info(
                "**Lección clave:** R² bajo no siempre significa 'modelo malo'. "
                "Puede significar que el fenómeno tiene alta variabilidad inherente (ruido real del mundo). "
                "Un R²=0.3 puede ser excelente en ciencias sociales y terrible en ingeniería de control."
            )

        # ── Efecto de Outliers ────────────────────────────────────────────────────
        with lim_tab2:
            st.subheader("¿Cómo afectan los outliers?")
            st.markdown("""
            OLS minimiza **cuadrados** — esto hace que puntos muy alejados tengan una influencia 
            desproporcionada en β₀ y β₁. Un solo outlier extremo puede sesgar toda la recta.
            """)

            col_c, col_p = st.columns([1, 2])
            with col_c:
                n_out = st.slider("Número de outliers", 0, 8, 0, key=f"{PFX}_n_out")
                mag_out = st.slider("Magnitud (× std Y)", 2.0, 10.0, 4.0, 0.5,
                                    key=f"{PFX}_mag_out")
                out_dir = st.radio("Dirección del outlier", ["Positivo", "Negativo", "Mixto"],
                                   horizontal=True, key=f"{PFX}_dir_out")

            with col_p:
                X_o = X.copy()
                y_o = y.copy()
                if n_out > 0:
                    rng = np.random.default_rng(77)
                    idxs = rng.choice(len(X), n_out, replace=False)
                    dirs = {"Positivo": 1, "Negativo": -1, "Mixto": None}
                    for idx in idxs:
                        d = dirs[out_dir] if dirs[out_dir] else rng.choice([-1, 1])
                        y_o[idx] += d * mag_out * y.std()

                Do = split_fit_ols(X_o, y_o, test_size=sp["test_size"],
                                   seed=int(sp["split_seed"]))
                b0_o, b1_o = Do["beta0"], Do["beta1"]

                import plotly.graph_objects as go
                X_line = np.linspace(X.min(), X.max(), 200)
                fig_o = go.Figure()
                fig_o.add_trace(go.Scatter(x=X_o, y=y_o, mode="markers",
                                           marker=dict(color="#2563EB", size=7, opacity=0.6),
                                           name="Datos"))
                fig_o.add_trace(go.Scatter(x=X_line, y=beta0 + beta1 * X_line, mode="lines",
                                           line=dict(color="#059669", width=2.5, dash="dash"),
                                           name=f"Sin outliers: β₁={beta1:.3f}"))
                fig_o.add_trace(go.Scatter(x=X_line, y=b0_o + b1_o * X_line, mode="lines",
                                           line=dict(color="#DC2626", width=2.5),
                                           name=f"Con outliers: β₁={b1_o:.3f}"))
                fig_o.update_layout(height=400, title="Impacto de Outliers en la Recta de Regresión",
                                     xaxis_title=feat, yaxis_title=tgt,
                                     plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                                     legend=dict(orientation="h", yanchor="bottom", y=1.02))
                st.plotly_chart(fig_o, width='stretch', key='pc_10')

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("R² train (limpio)", f"{metrics['r2']:.4f}")
            c2.metric("R² train (con outliers)", f"{Do['metrics_train']['r2']:.4f}",
                      delta=f"{Do['metrics_train']['r2'] - metrics['r2']:+.4f}")
            c3.metric("R² test (con outliers)", f"{Do['metrics_test']['r2']:.4f}",
                      delta=f"{Do['metrics_test']['r2'] - Do['metrics_train']['r2']:+.4f}")
            c4.metric("Cambio en β₁", f"{b1_o - beta1:+.4f}")

            st.warning("""
            **Estrategias de manejo de outliers:**
            1. **Investigar primero** — ¿error de medición o fenómeno real?
            2. **Winsorización** — reemplazar extremos por percentiles (P5/P95)
            3. **Regresión Robusta** — Huber regression, RANSAC (menos sensibles a outliers)
            4. **Transformación de Y** — log(Y) reduce el impacto de valores extremos
            """)

        # ── No Linealidad ─────────────────────────────────────────────────────────
        with lim_tab3:
            st.subheader("¿Qué pasa con relaciones no lineales?")
            st.markdown("""
            Si la relación verdadera entre X e Y es no lineal (cuadrática, exponencial, sigmoide), 
            forzar un modelo lineal produce **residuales con patrones sistemáticos** — 
            la señal más clara de que el modelo está mal especificado.
            """)

            nonlin_type = st.radio(
                "Tipo de relación",
                ["Cuadrática", "Exponencial", "Sinusoidal", "Escalón"],
                horizontal=True, key=f"{PFX}_nonlin",
            )

            rng = np.random.default_rng(42)
            X_nl = np.linspace(0, 10, 200)
            noise_nl = rng.normal(0, 0.5, 200)

            fn_map = {
                "Cuadrática":   lambda x: 0.5 * x**2 - 3*x + 5 + noise_nl,
                "Exponencial":  lambda x: np.exp(0.4 * x) + noise_nl * 3,
                "Sinusoidal":   lambda x: 5 * np.sin(x) + noise_nl * 0.8,
                "Escalón":      lambda x: np.where(x < 5, 2.0, 8.0) + noise_nl * 0.5,
            }

            y_nl = fn_map[nonlin_type](X_nl)
            _, b0_nl, b1_nl, yp_nl, res_nl, met_nl = fit_ols(X_nl, y_nl)

            col_a, col_b = st.columns(2)
            with col_a:
                fig_nl = plot_scatter_regression(X_nl, y_nl, b0_nl, b1_nl,
                                                  show_residuals=True,
                                                  feature_name="X", target_name="Y")
                st.plotly_chart(fig_nl, width='stretch', key='pc_11')
            with col_b:
                fig_res_nl = plot_residuals_vs_fitted(yp_nl, res_nl)
                st.plotly_chart(fig_res_nl, width='stretch', key='pc_12')

            st.metric("R² del modelo lineal (equivocado)", f"{met_nl['r2']:.4f}")
            st.error(
                f"⚠️ El gráfico de residuales muestra un **patrón claro** — la relación no es lineal. "
                f"Un R²={met_nl['r2']:.3f} puede parecer razonable pero el modelo está mal especificado. "
                f"Solución: transformar X, usar Regresión Polinomial, o un modelo no paramétrico."
            )

        # ── Checklist ─────────────────────────────────────────────────────────────
        with lim_tab4:
            st.subheader("📋 Checklist de Mejores Prácticas")
            st.markdown(
                "Antes de publicar o presentar un modelo de Regresión Lineal Simple, "
                "verifica cada punto:"
            )

            items = [
                ("Verificar linealidad con scatter plot antes de entrenar",
                 "Ahorra tiempo y evita modelos mal especificados desde el inicio."),
                ("Revisar el gráfico de residuales vs. ajustados",
                 "Es la prueba más potente de especificación correcta del modelo."),
                ("Validar normalidad con Q-Q plot (o Shapiro-Wilk si n < 50)",
                 "Necesario para que los p-valores e intervalos de confianza de β sean válidos."),
                ("Detectar y documentar outliers antes de eliminarlos",
                 "Nunca eliminar datos sin justificación científica o de negocio."),
                ("Nunca extrapolar fuera del rango de X observado",
                 "La linealidad puede romperse completamente fuera del dominio observado."),
                ("Evaluar con validación cruzada (CV), no solo en train",
                 "R² en entrenamiento es optimista — el CV da el desempeño real esperado."),
                ("Establecer un baseline: ¿supera predecir siempre ȳ?",
                 f"Tu RMSE actual ({metrics['rmse']:.3f}) vs std(Y) ({y.std():.3f})."),
                ("Reportar intervalos de confianza de β, no solo el punto estimado",
                 "Un β₁=2.0 con IC [1.9, 2.1] es muy distinto a uno con IC [-5, 9]."),
                ("Interpretar β₁ como asociación, no causalidad",
                 "Regresión describe covariación — causalidad requiere diseño experimental o RDD/IV."),
                ("Documentar y versionar el dataset y el código del modelo",
                 "Reproducibilidad es un requisito profesional y científico."),
            ]

            checked = []
            for i, (titulo, desc) in enumerate(items):
                ok = st.checkbox(titulo, key=f"{PFX}_chk_{i}")
                if ok:
                    st.caption(f"   ✅ {desc}")
                checked.append(ok)

            pct = sum(checked) / len(checked)
            st.progress(pct, text=f"Completado: {sum(checked)}/{len(checked)} ({pct*100:.0f}%)")

            st.divider()
            st.subheader("🗺️ ¿Cuándo escalar a otro modelo?")
            st.markdown("""
            | Situación | Modelo recomendado | Módulo |
            |-----------|-------------------|--------|
            | Múltiples predictores relevantes | Regresión Lineal Múltiple | M2 |
            | Overfitting / muchos features | Ridge o Lasso | M3 |
            | Variable objetivo binaria (0/1) | Regresión Logística | M4 |
            | Variable objetivo multiclase | Logística Multinomial | M5 |
            | Relación no lineal + interpretabilidad | Árbol de Decisión | M7 |
            | Alta dimensionalidad + no linealidad | Random Forest / XGBoost | M8/M9 |
            | Pocas dimensiones + márgenes claros | SVM | M10 |
            """)
