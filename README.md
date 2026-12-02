# AgroPredict AI

Sistema académico de clasificación de rendimiento y riesgo productivo agrícola para Sinaloa, México.

## Fuente oficial

Datos Abiertos Agrícolas de la Dirección General del Servicio de Información Agroalimentaria y Pesquera (DGSIAP/SIAP):
https://nube.agricultura.gob.mx/datosAbiertos/Agricola.php

El script `preparar_datos.py` descarga los CSV anuales enlazados en el portal, filtra Sinaloa y genera `datos_agricolas.csv`. No crea datos sintéticos. La página oficial informa cobertura municipal 2003-2025 y publica variables como superficie sembrada/cosechada/siniestrada, producción, rendimiento y precio medio rural.

## Instalación en Windows

1. Descomprime el proyecto fuera de OneDrive, por ejemplo `C:\Proyectos_ISOF\AgroPredict_AI`.
2. Abre esa carpeta en VS Code.
3. En la terminal ejecuta:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install -r requirements.txt
```

4. Descarga y prepara los datos oficiales:

```powershell
python preparar_datos.py
```

5. Comprueba que `datos_agricolas.csv` tenga registros de Sinaloa y varias temporadas/cultivos.
6. Entrena y evalúa:

```powershell
python entrenar.py
```

Se genera `modelo_agricola.pkl`. El script imprime Accuracy, reporte de clasificación y matriz de confusión. El objetivo >=80% es una meta de evaluación, no se garantiza; no se manipulan etiquetas ni resultados para forzarla.

7. Configura Groq. Crea `.streamlit/secrets.toml` a partir de `.streamlit/secrets.toml.example` y pega tu clave real. Nunca subas el archivo real a GitHub.
8. Ejecuta:

```powershell
streamlit run app.py
```

## Definición de las clases

Las clases se derivan del rendimiento (toneladas/hectárea) dentro de cada cultivo, para evitar comparar directamente rendimientos de cultivos diferentes:

- 0: tercil superior del rendimiento histórico del cultivo (favorable).
- 1: tercil intermedio (moderado).
- 2: tercil inferior (bajo).

Se requieren al menos 9 registros por cultivo para construir sus terciles. La etiqueta se calcula con rendimiento histórico; el rendimiento no se utiliza como variable de entrada, evitando fuga directa del objetivo.

## Variables del modelo

Categóricas: cultivo, ciclo y modalidad hídrica.

Numéricas: superficie sembrada (ha), superficie cosechada (ha), superficie siniestrada (ha) y precio medio rural ($/ton).

## Publicación

Sube a GitHub `preparar_datos.py`, `datos_agricolas.csv`, `entrenar.py`, `modelo_agricola.pkl`, `app.py`, `requirements.txt`, `.gitignore` y este README. No subas `.streamlit/secrets.toml`.

En Streamlit Community Cloud selecciona `app.py` como archivo principal. En Settings > Secrets agrega:

```toml
GROQ_API_KEY = "tu_clave_real"
```

El dashboard utiliza el modelo `.pkl` y no necesita leer el CSV al ejecutarse.

## Limitaciones de interpretación

Este modelo clasifica registros estadísticos históricos de producción. No mide directamente humedad, temperatura, fertilidad del suelo, plagas, enfermedades ni clima. Las probabilidades son estimaciones del clasificador y no constituyen garantía de cosecha o asesoría agronómica profesional.
