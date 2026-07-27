"""views/home.py"""
import streamlit as st

def render():
    st.title("🧠 ML Edu Suite")
    st.markdown("#### Suite Educativa Interactiva — Modelos de Machine Learning Supervisado")
    st.markdown("Diseñada para estudiantes de **Ingeniería de Sistemas de Información** (8vo y 9no ciclo).")
    st.divider()

    st.markdown("## 🗺️ Mapa de la Suite")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown("""
#### 📉 Fase 1 — Regresión
| Estado | Módulo |
|--------|--------|
| ✅ | Regresión Lineal Simple |
| 🔜 | Regresión Lineal Múltiple |
| 🔜 | Ridge & Lasso |
""")
    with col2:
        st.markdown("""
#### 🔀 Fase 2 — Puente
| Estado | Módulo |
|--------|--------|
| 🔜 | Regresión Logística |
| 🔜 | Logística Multinomial |
""")
    with col3:
        st.markdown("""
#### 🌳 Fase 3 — Clasificación
| Estado | Módulo |
|--------|--------|
| 🔜 | K-Nearest Neighbors |
| 🔜 | Decision Tree |
| 🔜 | Random Forest |
| 🔜 | XGBoost |
| 🔜 | SVM |
| 🔜 | Naive Bayes |
""")
    with col4:
        st.markdown("""
#### 🔍 Fase 4 — No Supervisado
| Estado | Módulo |
|--------|--------|
| 🔜 | K-Means |
""")

    st.divider()
    st.markdown("## 📋 Estructura de Cada Módulo")
    st.markdown("Cada modelo sigue la misma arquitectura de **7 pestañas** — el mismo patrón mental para cada algoritmo.")

    tabs_info = [
        ("📖", "Teoría",        "Fundamentos matemáticos, supuestos, ecuaciones LaTeX, cuándo usar"),
        ("📊", "Datos",         "Carga datasets: sintético, clásicos de sklearn o tu propio CSV"),
        ("📐", "Geometría",     "Visualización geométrica del modelo, modo 'Adivina la recta'"),
        ("⚙️", "Entrenamiento", "Cómo aprende el modelo: OLS, Gradient Descent, superficies de costo"),
        ("🎛️", "Parámetros",   "Parámetros aprendidos vs. hiperparámetros con impacto en tiempo real"),
        ("🔬", "Diagnóstico",   "Métricas (R², RMSE, MAE), residuales, Q-Q plot, semáforo de supuestos"),
        ("⚠️", "Limitaciones", "Casos límite, outliers, ruido extremo, checklist de mejores prácticas"),
    ]
    for icon, nombre, descripcion in tabs_info:
        with st.expander(f"{icon} **{nombre}**"):
            st.markdown(descripcion)

    st.divider()
    st.markdown("## 🚀 ¿Por dónde empezar?")
    st.info("👈 Usa el menú lateral para navegar. **Empieza por Regresión Lineal Simple** — es la base conceptual de todos los modelos supervisados.")
    st.markdown("---")
    st.caption("ML Edu Suite · Ingeniería de Sistemas de Información · Construido con Streamlit + scikit-learn + Plotly")
