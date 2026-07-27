"""
app.py — Punto de entrada de la Suite Educativa ML
Ejecutar con: streamlit run app.py
"""
import streamlit as st

st.set_page_config(
    page_title="ML Edu Suite",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": (
            "**ML Edu Suite** — Suite Educativa de Machine Learning Supervisado\n\n"
            "Construida con Streamlit · scikit-learn · Plotly · SciPy\n\n"
            "Ingeniería de Sistemas de Información · 8vo–9no Ciclo"
        )
    },
)

if "current_page" not in st.session_state:
    st.session_state["current_page"] = "home"

def go(page: str):
    st.session_state["current_page"] = page

with st.sidebar:
    st.markdown("# 🧠 ML Edu Suite")
    st.caption("Modelos Supervisados de Machine Learning")
    st.divider()

    st.markdown("### 🏠 General")
    if st.button("🏠 Inicio", key="nav_home", width="stretch"):
        go("home")

    st.divider()
    st.markdown("### 📉 Fase 1 — Regresión")
    if st.button("📈 M1: Regresión Lineal Simple", key="nav_m1", width="stretch"):
        go("m1_lineal_simple")
    st.button("📊 M2: Regresión Lineal Múltiple", key="nav_m2", disabled=True, width="stretch", help="Próximamente")
    st.button("🔒 M3: Ridge & Lasso", key="nav_m3", disabled=True, width="stretch", help="Próximamente")

    st.divider()
    st.markdown("### 🔀 Fase 2 — Puente")
    st.button("🔮 M4: Regresión Logística", key="nav_m4", disabled=True, width="stretch", help="Próximamente")
    st.button("🌐 M5: Logística Multinomial", key="nav_m5", disabled=True, width="stretch", help="Próximamente")

    st.divider()
    st.markdown("### 🌳 Fase 3 — Clasificación")
    st.button("🔵 M6: K-Nearest Neighbors", key="nav_m6", disabled=True, width="stretch", help="Próximamente")
    st.button("🌲 M7: Decision Tree", key="nav_m7", disabled=True, width="stretch", help="Próximamente")
    st.button("🌳 M8: Random Forest", key="nav_m8", disabled=True, width="stretch", help="Próximamente")
    st.button("⚡ M9: XGBoost", key="nav_m9", disabled=True, width="stretch", help="Próximamente")
    st.button("📐 M10: SVM", key="nav_m10", disabled=True, width="stretch", help="Próximamente")
    st.button("📋 M11: Naive Bayes", key="nav_m11", disabled=True, width="stretch", help="Próximamente")

    st.divider()
    st.markdown("### 🔍 Fase 4 — No Supervisado")
    st.button("⭕ M12: K-Means", key="nav_m12", disabled=True, width="stretch", help="Próximamente")

    st.divider()
    st.caption("v0.1.0 · Fase 1 en desarrollo")

# ── Router ────────────────────────────────────────────────────────────────────
page = st.session_state["current_page"]

if page == "home":
    from views.home import render
    render()
elif page == "m1_lineal_simple":
    from views.regresion.lineal_simple import render
    render()
else:
    st.error("Página no encontrada. Usa el menú lateral para navegar.")
