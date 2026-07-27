# 🧠 ML Edu Suite

Suite educativa interactiva de Machine Learning Supervisado, construida con Streamlit.

**Destinada a estudiantes de Ingeniería de Sistemas de Información (8vo–9no ciclo).**

---

## 🚀 Instalación y Ejecución Local

### 1. Clonar el repositorio
```bash
git clone https://github.com/tu-usuario/ml-edu-suite.git
cd ml-edu-suite
```

### 2. Crear entorno virtual (recomendado)
```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

### 3. Instalar dependencias
```bash
pip install -r requirements.txt
```

### 4. Ejecutar la aplicación
```bash
streamlit run app.py
```

La aplicación estará disponible en `http://localhost:8501`.

---

## ☁️ Deploy en Streamlit Community Cloud

1. Sube este repositorio a tu cuenta de GitHub (ver guía detallada abajo)
2. Ve a [share.streamlit.io](https://share.streamlit.io) e inicia sesión con GitHub
3. Click **"Create app"** → **"Yup, I have an app"**
4. Configura:
   - **Repository:** `tu-usuario/ml-edu-suite`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **Python version** (en *Advanced settings*): `3.12` (por defecto)
5. Click **Deploy**. La app queda en `https://<subdominio>.streamlit.app`

> Tras el primer deploy, cada `git push` a `main` actualiza la app automáticamente.

---

## 📁 Estructura del Proyecto

```
ml-edu-suite/
│
├── app.py                          # Punto de entrada + navegación
│
├── views/
│   ├── home.py                     # Página de inicio
│   └── regresion/
│       └── lineal_simple.py        # M1: Regresión Lineal Simple (7 tabs)
│
├── components/
│   └── dataset_loader.py           # Cargador de datos reutilizable
│
├── utils/
│   ├── data_generators.py          # Generadores de datos sintéticos
│   ├── model_helpers.py            # OLS, GD, métricas, diagnósticos
│   └── plots.py                    # Funciones Plotly reutilizables
│
├── .streamlit/
│   └── config.toml                 # Tema visual
│
└── requirements.txt
```

---

## 🗺️ Roadmap de Módulos

| Estado | Módulo | Fase |
|--------|--------|------|
| ✅ | M1: Regresión Lineal Simple | Regresión |
| 🔜 | M2: Regresión Lineal Múltiple | Regresión |
| 🔜 | M3: Ridge & Lasso | Regresión |
| 🔜 | M4: Regresión Logística | Puente |
| 🔜 | M5: Logística Multinomial | Puente |
| 🔜 | M6: K-Nearest Neighbors | Clasificación |
| 🔜 | M7: Decision Tree | Clasificación |
| 🔜 | M8: Random Forest | Clasificación |
| 🔜 | M9: XGBoost | Clasificación |
| 🔜 | M10: SVM | Clasificación |
| 🔜 | M11: Naive Bayes | Clasificación |
| 🔜 | M12: K-Means | No Supervisado |

---

## 🛠️ Stack Tecnológico

| Rol | Librería |
|-----|---------|
| UI / App | `streamlit >= 1.36` |
| Plots interactivos | `plotly >= 5.18` |
| Machine Learning | `scikit-learn >= 1.3` |
| Estadística | `scipy >= 1.11` |
| Cálculo numérico | `numpy >= 1.24`, `pandas >= 2.0` |

---

## 📋 Estructura de Cada Módulo (7 Pestañas)

Todos los módulos siguen el mismo patrón pedagógico:

1. **📖 Teoría** — Fundamentos matemáticos, supuestos, LaTeX
2. **📊 Datos** — Sintético / Clásico / CSV propio
3. **📐 Geometría** — Visualización geométrica interactiva
4. **⚙️ Entrenamiento** — Cómo aprende el algoritmo
5. **🎛️ Parámetros** — Parámetros aprendidos vs. hiperparámetros
6. **🔬 Diagnóstico** — Métricas + gráficos + semáforo de supuestos
7. **⚠️ Limitaciones** — Casos límite + checklist de mejores prácticas
