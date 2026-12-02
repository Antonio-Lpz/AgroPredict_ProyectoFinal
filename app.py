from pathlib import Path
import os
from datetime import datetime
import joblib
import pandas as pd
import streamlit as st
from groq import Groq

BASE = Path(__file__).resolve().parent
MODELO_PATH = BASE / "modelo_agricola.pkl"

st.set_page_config(page_title="AgroPredict AI", page_icon="🌱", layout="wide")
st.title("🌱 AgroPredict AI")
st.caption("Sistema de clasificación de rendimiento y riesgo productivo agrícola · Sinaloa, México")

@st.cache_resource
def cargar_modelo():
    if not MODELO_PATH.exists():
        raise FileNotFoundError("No se encontró modelo_agricola.pkl. Ejecuta entrenar.py antes de iniciar la aplicación.")
    return joblib.load(MODELO_PATH)

try:
    bundle = cargar_modelo()
    modelo = bundle["model"]
except Exception as e:
    st.error(f"No fue posible cargar el modelo: {e}")
    st.stop()

st.sidebar.header("Parámetros del cultivo")
st.sidebar.caption("Selecciona el contexto y ajusta los indicadores agrícolas.")
cultivo = st.sidebar.selectbox("Cultivo", bundle["crops"])
ciclo = st.sidebar.selectbox("Ciclo agrícola", bundle["cycles"])
modalidad = st.sidebar.selectbox("Modalidad hídrica", bundle["modalities"])

valores = {}
labels = {
    "superficie_sembrada": ("Superficie sembrada", "ha"),
    "superficie_cosechada": ("Superficie cosechada", "ha"),
    "superficie_siniestrada": ("Superficie siniestrada", "ha"),
    "precio_medio_rural": ("Precio medio rural", "$/ton"),
}
for campo, (label, unidad) in labels.items():
    r = bundle["ranges"][campo]
    minimo, maximo = float(r["min"]), float(r["max"])
    if minimo == maximo:
        maximo = minimo + 1.0
    valores[campo] = st.sidebar.number_input(
        f"{label} ({unidad})", min_value=0.0, max_value=maximo * 1.5,
        value=min(max(float(r["median"]), 0.0), maximo * 1.5), step=max((maximo-minimo)/100, 0.1),
        help=f"Rango observado en el entrenamiento: {minimo:,.2f} a {r['max']:,.2f}"
    )

entrada = pd.DataFrame([{
    "cultivo": cultivo, "ciclo": ciclo, "modalidad": modalidad,
    **valores
}])[bundle["features"]]

st.subheader("Indicadores del escenario agrícola")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Superficie sembrada", f"{valores['superficie_sembrada']:,.2f} ha")
c2.metric("Superficie cosechada", f"{valores['superficie_cosechada']:,.2f} ha")
c3.metric("Superficie siniestrada", f"{valores['superficie_siniestrada']:,.2f} ha")
c4.metric("Precio medio rural", f"${valores['precio_medio_rural']:,.2f}/ton")

st.markdown(f"**Cultivo:** {cultivo} &nbsp; · &nbsp; **Ciclo:** {ciclo} &nbsp; · &nbsp; **Modalidad:** {modalidad}")
prediccion = int(modelo.predict(entrada)[0])
probabilidades = modelo.predict_proba(entrada)[0]
clases = list(modelo.classes_)
prob = {int(clase): float(p) for clase, p in zip(clases, probabilidades)}
nombres = {0: "Rendimiento favorable", 1: "Rendimiento moderado", 2: "Rendimiento bajo"}

st.subheader("Diagnóstico predictivo")
if prediccion == 0:
    st.success(f"{nombres[prediccion]} · Probabilidad del modelo: {prob.get(0,0):.1%}")
elif prediccion == 1:
    st.warning(f"{nombres[prediccion]} · Probabilidad del modelo: {prob.get(1,0):.1%}")
else:
    st.error(f"{nombres[prediccion]} · Probabilidad del modelo: {prob.get(2,0):.1%}")

st.write("**Distribución de probabilidades**")
prob_df = pd.DataFrame({"Categoría": [nombres[k] for k in [0,1,2]], "Probabilidad": [prob.get(k,0.0) for k in [0,1,2]]})
st.bar_chart(prob_df.set_index("Categoría"))
st.caption("Las probabilidades son estimaciones del clasificador, no garantías de rendimiento futuro. La categoría se definió con terciles históricos por cultivo.")

st.divider()
st.subheader("🤖 Dictamen técnico generado con Groq")

def obtener_api_key():
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return os.getenv("GROQ_API_KEY")

if st.button("Generar dictamen / orden técnica", type="primary"):
    api_key = obtener_api_key()
    if not api_key:
        st.warning("No se configuró GROQ_API_KEY. El diagnóstico de Machine Learning sigue disponible. Agrega la clave en .streamlit/secrets.toml o en los Secrets de Streamlit Cloud.")
    else:
        try:
            client = Groq(api_key=api_key)
            modelos_activos = [m.id for m in client.models.list().data
                if not any(x in m.id.lower() for x in ["whisper", "guard", "tts", "playai", "embed"])]
            if not modelos_activos:
                raise RuntimeError("Groq no devolvió modelos de chat disponibles para esta clave.")
            modelo_groq = next((m for m in modelos_activos if "llama" in m.lower()), modelos_activos[0])
            folio = "AGRO-" + datetime.now().strftime("%Y%m%d-%H%M%S")
            datos = {
                "cultivo": cultivo, "ciclo": ciclo, "modalidad": modalidad,
                **{k: round(v, 3) for k,v in valores.items()},
                "clasificacion_ml": nombres[prediccion],
                "probabilidades": {nombres[k]: round(prob.get(k,0)*100,2) for k in [0,1,2]},
            }
            system_prompt = "Eres un Ingeniero Agrónomo especialista en producción agrícola de Sinaloa, México. Interpreta exclusivamente los datos proporcionados. No afirmes que mediste humedad, nutrientes, plagas o clima porque no se proporcionan esos datos. Distingue claramente una clasificación estadística histórica de un diagnóstico de campo. Si la clase es favorable, emite un dictamen breve de monitoreo. Si es moderada o baja, genera una ORDEN TÉCNICA AGRÍCOLA en Markdown con Folio, Diagnóstico, exactamente 3 acciones técnicas concretas y Equipo de Protección Personal (EPP) pertinente. Para clase baja, prioriza evaluación de campo y medidas urgentes proporcionadas, sin recomendar aplicaciones químicas específicas sin diagnóstico. No inventes datos." 
            user_prompt = f"Folio: {folio}\nDatos del escenario: {datos}\nGenera el dictamen correspondiente a la clasificación del modelo."
            respuesta = client.chat.completions.create(
                model=modelo_groq,
                messages=[{"role":"system","content":system_prompt},{"role":"user","content":user_prompt}],
                temperature=0.3,
                max_tokens=1000,
            )
            st.markdown(respuesta.choices[0].message.content)
            st.caption(f"Modelo Groq utilizado: {modelo_groq}")
        except Exception as e:
            st.error(f"No se pudo generar el documento con Groq: {e}")
            st.info("El diagnóstico de Machine Learning permanece disponible. Verifica tu API Key, cuota y conexión.")

with st.expander("Metodología y fuente de datos"):
    st.write("El modelo se entrena con estadísticas agrícolas anuales del SIAP filtradas para Sinaloa. La etiqueta 0 corresponde al tercil superior de rendimiento histórico dentro de cada cultivo; 1 al tercil intermedio; y 2 al tercil inferior. Las entradas son superficie sembrada, cosechada, siniestrada, precio medio rural, cultivo, ciclo y modalidad.")
    st.markdown("Fuente oficial: [Datos Abiertos Agrícolas de la DGSIAP](https://nube.agricultura.gob.mx/datosAbiertos/Agricola.php).")
    st.write(f"Accuracy del conjunto de prueba durante entrenamiento: {bundle.get('accuracy', 0):.1%}")
