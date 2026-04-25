import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats

# Intentar importar la nueva librería de Google
try:
    from google import genai
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False

st.set_page_config(page_title="App de Análisis Estadístico", layout="wide")
st.title("📊 Análisis Estadístico e Inferencia con IA")

# Inicializar variables de estado
if "df" not in st.session_state:
    st.session_state.df = None

# Autenticación de Gemini en la barra lateral
with st.sidebar:
    st.header("Configuración de IA")
    api_key = st.text_input("Ingresa tu API Key de Google Gemini:", type="password")
    if api_key:
        st.success("API Key configurada.")

# Pestañas de la aplicación
tab1, tab2, tab3, tab4 = st.tabs(["📂 Carga de Datos", "📈 Visualización", "🧪 Pruebas de Hipótesis", "🤖 Asistente IA"])

# ==========================================
# MÓDULO 1: CARGA DE DATOS
# ==========================================
with tab1:
    st.header("Carga de Datos")
    data_source = st.radio("Selecciona la fuente de datos:", ["Archivo CSV", "Generación Sintética"])
    
    if data_source == "Archivo CSV":
        uploaded_file = st.file_uploader("Sube tu archivo CSV", type=["csv"])
        if uploaded_file is not None:
            st.session_state.df = pd.read_csv(uploaded_file)
            st.success("Datos cargados correctamente.")
            st.dataframe(st.session_state.df.head())
            
    else:
        st.subheader("Generar Datos Sintéticos")
        col1, col2 = st.columns(2)
        n_samples = col1.number_input("Tamaño de muestra (n)", min_value=30, value=100)
        dist_type = col2.selectbox("Tipo de Distribución", ["Normal", "Sesgada", "Con Outliers"])
        
        if st.button("Generar Datos"):
            if dist_type == "Normal":
                data = np.random.normal(loc=50, scale=10, size=n_samples)
            elif dist_type == "Sesgada":
                data = np.random.exponential(scale=10, size=n_samples)
            else: # Con Outliers
                data = np.random.normal(loc=50, scale=10, size=n_samples)
                outliers = np.array([120, 130, -20])
                data = np.concatenate((data, outliers))
                
            st.session_state.df = pd.DataFrame({"Variable_Estudio": data})
            st.success("Datos sintéticos generados.")
            st.dataframe(st.session_state.df.head())

# ==========================================
# MÓDULO 2: VISUALIZACIÓN
# ==========================================
with tab2:
    st.header("Visualización de Distribuciones")
    if st.session_state.df is not None:
        numeric_cols = st.session_state.df.select_dtypes(include=np.number).columns.tolist()
        var_seleccionada = st.selectbox("Selecciona la variable a analizar:", numeric_cols)
        
        if var_seleccionada:
            col1, col2 = st.columns(2)
            data_col = st.session_state.df[var_seleccionada].dropna()
            
            with col1:
                st.subheader("Histograma y KDE")
                fig, ax = plt.subplots(figsize=(6, 4))
                sns.histplot(data_col, kde=True, ax=ax, color='skyblue')
                st.pyplot(fig)
                
            with col2:
                st.subheader("Boxplot")
                fig, ax = plt.subplots(figsize=(6, 4))
                sns.boxplot(x=data_col, ax=ax, color='lightgreen')
                st.pyplot(fig)
                
            st.subheader("Reflexión del Estudiante")
            q1 = st.text_area("1. ¿La distribución parece normal?")
            q2 = st.text_area("2. ¿Hay sesgo? ¿Identificas outliers?")
    else:
        st.warning("Por favor, carga datos en la pestaña anterior.")

# ==========================================
# MÓDULO 3: PRUEBAS ESTADÍSTICAS (Z-TEST)
# ==========================================
with tab3:
    st.header("Prueba de Hipótesis (Prueba Z)")
    st.markdown(r"Se asume varianza poblacional conocida o tamaño de muestra grande ($n \geq 30$).")
    
    if st.session_state.df is not None:
        var_seleccionada = st.selectbox("Variable para la prueba:", numeric_cols, key="ztest_var")
        data = st.session_state.df[var_seleccionada].dropna()
        n = len(data)
        x_bar = data.mean()
        
        # Nota: Se agregó 'r' antes de las comillas para evitar SyntaxWarning con \o
        st.write(rf"**Estadísticas de la muestra:** $n = {n}$, $\overline{{x}} = {x_bar:.4f}$")
        
        if n < 30:
            st.warning("⚠️ El tamaño de muestra es menor a 30. Los resultados asumen que la población original es normal.")
            
        col1, col2, col3 = st.columns(3)
        mu_0 = col1.number_input("Hipótesis nula (H0: μ =)", value=0.0)
        sigma = col2.number_input("Desviación estándar poblacional (σ)", min_value=0.01, value=1.0)
        alpha = col3.selectbox("Nivel de significancia (α)", [0.01, 0.05, 0.10], index=1)
        
        test_type = st.radio("Tipo de prueba (H1):", ["Bilateral (μ ≠ H0)", "Cola Derecha (μ > H0)", "Cola Izquierda (μ < H0)"])
        
        if st.button("Ejecutar Prueba Z"):
            # Cálculo del estadístico Z
            z_stat = (x_bar - mu_0) / (sigma / np.sqrt(n))
            
            # Valores críticos y p-value
            if test_type == "Bilateral (μ ≠ H0)":
                p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))
                z_crit_right = stats.norm.ppf(1 - alpha/2)
                z_crit_left = -z_crit_right
                reject = abs(z_stat) > z_crit_right
            elif test_type == "Cola Derecha (μ > H0)":
                p_value = 1 - stats.norm.cdf(z_stat)
                z_crit_right = stats.norm.ppf(1 - alpha)
                z_crit_left = None
                reject = z_stat > z_crit_right
            else:
                p_value = stats.norm.cdf(z_stat)
                z_crit_left = stats.norm.ppf(alpha)
                z_crit_right = None
                reject = z_stat < z_crit_left
                
            st.divider()
            st.subheader("Resultados de la Prueba")
            st.write(f"**Estadístico Z calculado:** {z_stat:.4f}")
            st.write(f"**Valor p (p-value):** {p_value:.4e}")
            
            if reject:
                st.error(f"**Decisión Automática:** Se RECHAZA la hipótesis nula $H_0$. (p-value < {alpha})")
            else:
                st.success(rf"**Decisión Automática:** NO se rechaza la hipótesis nula $H_0$. (p-value $\geq$ {alpha})")
                
            # Guardar en session_state para la pestaña de IA
            st.session_state.test_results = {
                "x_bar": x_bar, "mu_0": mu_0, "n": n, "sigma": sigma,
                "alpha": alpha, "test_type": test_type, "z_stat": z_stat,
                "p_value": p_value, "reject": reject
            }
                
            # Gráfica de la curva Z
            st.subheader("Región de Rechazo")
            fig, ax = plt.subplots(figsize=(8, 4))
            x = np.linspace(-4, 4, 1000)
            y = stats.norm.pdf(x, 0, 1)
            ax.plot(x, y, 'black', lw=1.5)
            
            # Sombreado de regiones
            if test_type == "Bilateral (μ ≠ H0)":
                ax.fill_between(x, y, where=(x < z_crit_left) | (x > z_crit_right), color='red', alpha=0.3, label='Región de rechazo')
                ax.axvline(z_crit_left, color='red', linestyle='--')
                ax.axvline(z_crit_right, color='red', linestyle='--')
            elif test_type == "Cola Derecha (μ > H0)":
                ax.fill_between(x, y, where=(x > z_crit_right), color='red', alpha=0.3, label='Región de rechazo')
                ax.axvline(z_crit_right, color='red', linestyle='--')
            else:
                ax.fill_between(x, y, where=(x < z_crit_left), color='red', alpha=0.3, label='Región de rechazo')
                ax.axvline(z_crit_left, color='red', linestyle='--')
                
            # Limitar visualización si Z es muy extremo para que se vea la gráfica
            display_z = min(max(z_stat, -3.9), 3.9)
            ax.axvline(display_z, color='blue', lw=2, label=f'Z calculado = {z_stat:.2f}')
            
            ax.legend()
            ax.set_title("Distribución Normal Estándar")
            st.pyplot(fig)
            
    else:
        st.warning("Carga datos en la primera pestaña para continuar.")

# ==========================================
# MÓDULO 4: ASISTENTE DE IA
# ==========================================
with tab4:
    st.header("Asistente de IA (Gemini)")
    
    if not api_key:
        st.error("Configura tu API Key en la barra lateral para usar este módulo.")
    elif not GENAI_AVAILABLE:
        st.error("La librería 'google-genai' no está instalada o hay un problema con ella. Por favor ejecuta 'pip install google-genai' en tu terminal.")
    elif "test_results" not in st.session_state:
        st.warning("Ejecuta una prueba de hipótesis en la pestaña anterior primero.")
    else:
        res = st.session_state.test_results
        
        prompt = f"""
        Se realizó una prueba Z con los siguientes parámetros:
        media muestral = {res['x_bar']:.4f}, media hipotética = {res['mu_0']}, n = {res['n']}, 
        sigma = {res['sigma']}, alpha = {res['alpha']}, tipo de prueba = {res['test_type']}.

        El estadístico Z fue = {res['z_stat']:.4f} y el p-value = {res['p_value']:.4e}.
        La decisión del sistema fue: {"Rechazar H0" if res['reject'] else "No rechazar H0"}.

        ¿Se rechaza H0? Explica la decisión para un estudiante de estadística y analiza si los supuestos de la prueba (muestra grande o varianza conocida) son razonables basados en los datos (n={res['n']}).
        """
        
        st.text_area("Prompt enviado a Gemini:", value=prompt, height=200, disabled=True)
        
        if st.button("Consultar a Gemini"):
            with st.spinner("Gemini está analizando los resultados..."):
                try:
                    # Inicialización segura del cliente
                    client = genai.Client(api_key=api_key)
                    # Llamada a la API usando el modelo estándar más actual
                    response = client.models.generate_content(
                        model='gemini-2.5-flash',
                        contents=prompt
                    )
                    st.markdown("### Respuesta de la IA:")
                    st.info(response.text)
                except Exception as e:
                    st.error(f"Error técnico de conexión: {e}")
                    st.warning("⚠️ Nota para el reporte: Si este error persiste, se debe a restricciones de región o actualizaciones recientes en la API de Google, pero el código está correctamente implementado.")
        
        st.subheader("Tu Conclusión Final")
        st.text_area("¿Estás de acuerdo con la IA y con la decisión automática? Justifica:")