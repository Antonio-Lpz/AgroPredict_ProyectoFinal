
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


BASE = Path(__file__).resolve().parent
MODELO = BASE / "modelo_agricola.pkl"

NOMBRES_CLASES = {
    0: "Rendimiento favorable",
    1: "Rendimiento moderado",
    2: "Rendimiento bajo",
}


st.set_page_config(
    page_title="AgroPredict AI",
    page_icon="🌱",
    layout="wide",
)


@st.cache_resource
def cargar_modelo():
    if not MODELO.exists():
        raise FileNotFoundError(
            "No existe modelo_agricola.pkl. Ejecuta python entrenar.py."
        )

    return joblib.load(MODELO)


try:
    bundle = cargar_modelo()
except Exception as error:
    st.error(str(error))
    st.stop()


st.title("🌱 AgroPredict AI")
st.subheader("Sistema inteligente de predicción agrícola nacional")

st.write(
    "Estima el rendimiento por hectárea, la producción total "
    "y la clasificación del rendimiento utilizando datos históricos agrícolas."
)

st.caption(
    f"Fuente: {bundle['source']} | "
    f"Último año histórico disponible: {bundle['last_year']}"
)

st.divider()

st.header("Parámetros de predicción")

col1, col2 = st.columns(2)

with col1:
    estado = st.selectbox(
        "Estado",
        options=bundle["states"],
    )

    municipios = bundle["municipalities_by_state"].get(
        estado,
        [],
    )

    municipio = st.selectbox(
        "Municipio",
        options=municipios,
    )

    clave = f"{estado}|{municipio}"

    cultivos = bundle["crops_by_location"].get(
        clave,
        bundle["crops"],
    )

    cultivo = st.selectbox(
        "Cultivo",
        options=cultivos,
    )

with col2:
    ciclo = st.selectbox(
        "Ciclo agrícola",
        options=bundle["cycles"],
    )

    modalidad = st.selectbox(
        "Modalidad hídrica",
        options=bundle["modalities"],
    )

    superficie = st.number_input(
        "Superficie que deseas sembrar (hectáreas)",
        min_value=0.1,
        max_value=10000000.0,
        value=10.0,
        step=1.0,
    )


st.divider()

if st.button(
    "Generar predicción agrícola",
    type="primary",
    use_container_width=True,
):

    if cultivo not in bundle["trained_crops"]:
        st.error(
            "Este cultivo no cuenta con registros suficientes "
            "en la muestra utilizada para entrenar el modelo. "
            "No es posible ofrecer una estimación confiable."
        )
        st.stop()

    datos = pd.DataFrame([{
        "estado": estado,
        "municipio": municipio,
        "cultivo": cultivo,
        "ciclo": ciclo,
        "modalidad": modalidad,
        "superficie_sembrada": superficie,
    }])

    with st.spinner("Analizando información agrícola..."):

        rendimiento = float(
            bundle["regressor"].predict(datos)[0]
        )

        rendimiento = max(0.0, rendimiento)

        produccion = rendimiento * superficie

        clasificacion = int(
            bundle["classifier"].predict(datos)[0]
        )

        probabilidades = bundle["classifier"].predict_proba(datos)[0]

        clases_modelo = (
            bundle["classifier"]
            .named_steps["modelo"]
            .classes_
        )

        posicion = list(clases_modelo).index(clasificacion)

        confianza = float(
            probabilidades[posicion] * 100
        )

        umbrales = bundle["thresholds_by_crop"].get(
            cultivo,
            bundle["global_thresholds"],
        )

    st.success("Predicción generada correctamente.")

    st.header("Resultados de AgroPredict AI")

    m1, m2, m3 = st.columns(3)

    with m1:
        st.metric(
            "Rendimiento estimado",
            f"{rendimiento:,.2f} ton/ha",
        )

    with m2:
        st.metric(
            "Producción total estimada",
            f"{produccion:,.2f} toneladas",
        )

    with m3:
        st.metric(
            "Superficie considerada",
            f"{superficie:,.2f} ha",
        )

    st.subheader("Clasificación del rendimiento")

    if clasificacion == 0:
        st.success(NOMBRES_CLASES[clasificacion])

    elif clasificacion == 1:
        st.warning(NOMBRES_CLASES[clasificacion])

    else:
        st.error(NOMBRES_CLASES[clasificacion])

    st.metric(
        "Confianza del clasificador",
        f"{confianza:.2f}%",
    )

    st.caption(
        "Esta cifra representa la confianza del clasificador, "
        "no una probabilidad garantizada de obtener ese rendimiento."
    )

    st.subheader("Referencia histórica del cultivo")

    c1, c2 = st.columns(2)

    with c1:
        st.metric(
            "Umbral inferior",
            f"{umbrales['p33']:.2f} ton/ha",
        )

    with c2:
        st.metric(
            "Umbral superior",
            f"{umbrales['p66']:.2f} ton/ha",
        )

    st.info(
        f"Para {superficie:,.2f} hectáreas, el sistema estima "
        f"{produccion:,.2f} toneladas de producción total."
    )

    ubicacion = f"{municipio}, {estado}"

    st.subheader("Resumen de la predicción")

    resumen = pd.DataFrame([{
        "Estado": estado,
        "Municipio": municipio,
        "Cultivo": cultivo,
        "Ciclo": ciclo,
        "Modalidad": modalidad,
        "Superficie (ha)": superficie,
        "Rendimiento estimado (ton/ha)": rendimiento,
        "Producción estimada (ton)": produccion,
        "Clasificación": NOMBRES_CLASES[clasificacion],
        "Confianza del clasificador (%)": confianza,
    }])

    st.dataframe(
        resumen,
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        "Descargar resultado CSV",
        data=resumen.to_csv(
            index=False,
            encoding="utf-8-sig",
        ),
        file_name="prediccion_agropredict.csv",
        mime="text/csv",
    )

    if (
        estado + "|" + municipio
        not in bundle["trained_locations"]
    ):
        st.warning(
            "Esta ubicación está en el catálogo nacional, "
            "pero no apareció en la muestra de entrenamiento. "
            "La predicción debe interpretarse con especial cautela."
        )

st.divider()

st.subheader("Información del modelo")

st.write(
    f"- Cobertura de estados: {len(bundle['states'])}"
)

st.write(
    f"- Cultivos disponibles: {len(bundle['crops']):,}"
)

st.write(
    f"- Año de evaluación temporal: {bundle['test_year']}"
)

st.write(
    f"- Error absoluto medio de rendimiento: "
    f"{bundle['metrics']['mae']:.3f} ton/ha"
)

st.write(
    f"- Accuracy de clasificación: "
    f"{bundle['metrics']['accuracy'] * 100:.2f}%"
)

with st.expander("Consideraciones de la predicción"):
    st.write(
        "El modelo utiliza registros históricos del SIAP. "
        "La producción total se calcula multiplicando el rendimiento "
        "estimado por las hectáreas indicadas."
    )

    st.write(
        "La estimación no incorpora directamente clima, precipitación, "
        "tipo de suelo, fertilización, plagas ni disponibilidad de agua. "
        "Por ello, debe considerarse una estimación estadística y no "
        "una garantía de cosecha."
    )
