
from __future__ import annotations

import io
import re
import zipfile
import unicodedata
from pathlib import Path
from urllib.parse import urljoin

import pandas as pd
import requests

URL_PORTAL = "https://nube.agricultura.gob.mx/datosAbiertos/Agricola.php"
URL_2025 = "https://nube.agricultura.gob.mx/index.php?ANIO=2025&view=10AE434F-A2158368-A120BC5A-EDF4AFAA"

BASE = Path(__file__).resolve().parent
SALIDA = BASE / "datos_agricolas.csv"
ANIO_INICIAL = 2003
ANIO_FINAL = 2025

COLUMNAS_NUMERICAS = [
    "superficie_sembrada",
    "superficie_cosechada",
    "superficie_siniestrada",
    "produccion_ton",
    "rendimiento",
    "precio_medio_rural",
]


def normalizar(texto):
    texto = str(texto).strip().lower()
    texto = unicodedata.normalize("NFKD", texto)
    texto = texto.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]", "", texto)


def localizar_columnas(df):
    columnas = {normalizar(col): col for col in df.columns}

    alias = {
        "estado": [
            "nomestado",
            "nombreestado",
            "estado",
            "entidad",
            "entidadfederativa",
        ],
        "municipio": [
            "nommunicipio",
            "nombremunicipio",
            "municipio",
        ],
        "cultivo": [
            "nomcultivo",
            "nombrecultivo",
            "cultivo",
            "producto",
        ],
        "anio": [
            "anio",
            "ano",
            "year",
        ],
        "ciclo": [
            "nomcicloproductivo",
            "nomciclo",
            "ciclo",
            "cicloproductivo",
        ],
        "modalidad": [
            "nommodalidad",
            "modalidad",
            "modalidadhidrica",
        ],
        "superficie_sembrada": [
            "superficiesembrada",
            "sembrada",
            "sembradaha",
        ],
        "superficie_cosechada": [
            "superficiecosechada",
            "cosechada",
            "cosechadaha",
        ],
        "superficie_siniestrada": [
            "superficiesiniestrada",
            "siniestrada",
            "siniestradaha",
        ],
        "produccion_ton": [
            "volumenproduccion",
            "produccionton",
            "produccion",
        ],
        "rendimiento": [
            "rendimiento",
            "rendimientotonha",
        ],
        "precio_medio_rural": [
            "preciomediorural",
            "preciomedioruralpesoston",
            "pmr",
            "precio",
        ],
    }

    encontrados = {}

    for destino, opciones in alias.items():
        for opcion in opciones:
            if opcion in columnas:
                encontrados[destino] = columnas[opcion]
                break

    return encontrados


def leer_archivo(contenido):
    if contenido[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(contenido)) as archivo_zip:
            candidatos = [
                nombre
                for nombre in archivo_zip.namelist()
                if nombre.lower().endswith((".csv", ".txt"))
            ]

            if not candidatos:
                raise ValueError("El archivo ZIP no contiene CSV o TXT.")

            contenido = archivo_zip.read(candidatos[0])

    errores = []

    for encoding in ["utf-8-sig", "latin1"]:
        try:
            return pd.read_csv(
                io.BytesIO(contenido),
                sep=None,
                engine="python",
                encoding=encoding,
                dtype=str,
            )
        except Exception as error:
            errores.append(str(error))

    raise ValueError(
        "No fue posible leer el archivo: " + " | ".join(errores)
    )


def obtener_urls():
    print("Consultando el catálogo de datos abiertos del SIAP...")

    respuesta = requests.get(
        URL_PORTAL,
        timeout=60,
        headers={"User-Agent": "AgroPredictAI/1.0"},
    )

    respuesta.raise_for_status()

    encontrados = {}

    enlaces = re.findall(
        r'''href=["']([^"']*ANIO=\d+[^"']*)["']''',
        respuesta.text,
        flags=re.IGNORECASE,
    )

    for enlace in enlaces:
        enlace = enlace.replace("&amp;", "&")
        url = urljoin(URL_PORTAL, enlace)

        coincidencia = re.search(r"ANIO=(\d+)", url, flags=re.IGNORECASE)

        if coincidencia:
            anio = int(coincidencia.group(1))

            if ANIO_INICIAL <= anio <= ANIO_FINAL:
                encontrados[anio] = url

    encontrados.setdefault(2025, URL_2025)

    return sorted(encontrados.items())


def limpiar_texto(serie):
    return (
        serie.astype(str)
        .str.strip()
        .replace(
            {
                "": pd.NA,
                "nan": pd.NA,
                "None": pd.NA,
                "NULL": pd.NA,
            }
        )
    )


def convertir_numero(serie):
    texto = serie.astype(str).str.strip()

    texto = texto.str.replace(",", "", regex=False)
    texto = texto.str.replace("$", "", regex=False)
    texto = texto.str.replace(" ", "", regex=False)

    return pd.to_numeric(texto, errors="coerce")


def procesar_anio(anio, url, sesion):
    print(f"\nDescargando información del año {anio}...")

    respuesta = sesion.get(url, timeout=120)
    respuesta.raise_for_status()

    df = leer_archivo(respuesta.content)
    mapa = localizar_columnas(df)

    requeridas = [
        "estado",
        "municipio",
        "cultivo",
        "superficie_sembrada",
        "superficie_cosechada",
        "superficie_siniestrada",
        "produccion_ton",
        "rendimiento",
        "precio_medio_rural",
    ]

    faltantes = [col for col in requeridas if col not in mapa]

    if faltantes:
        print("Archivo omitido. Faltan columnas:", faltantes)
        print("Encabezados encontrados:", list(df.columns)[:30])
        return None

    salida = pd.DataFrame()

    for destino, columna_original in mapa.items():
        salida[destino] = df[columna_original]

    salida["estado"] = limpiar_texto(salida["estado"])
    salida["municipio"] = limpiar_texto(salida["municipio"])
    salida["cultivo"] = limpiar_texto(salida["cultivo"])

    salida = salida.dropna(
        subset=["estado", "municipio", "cultivo"]
    )

    salida = salida[
        ~salida["estado"].str.lower().isin(
            ["nacional", "total nacional", "no especificado"]
        )
    ]

    salida = salida[
        ~salida["municipio"].str.lower().isin(
            ["no especificado", "nacional", "total"]
        )
    ]

    if "anio" in salida.columns:
        salida["anio"] = convertir_numero(salida["anio"])
        salida["anio"] = salida["anio"].fillna(anio).astype(int)
    else:
        salida["anio"] = anio

    for columna in COLUMNAS_NUMERICAS:
        salida[columna] = convertir_numero(salida[columna])

    for columna in ["ciclo", "modalidad"]:
        if columna not in salida.columns:
            salida[columna] = "No especificado"

        salida[columna] = limpiar_texto(salida[columna])
        salida[columna] = salida[columna].fillna("No especificado")

    salida = salida.dropna(
        subset=COLUMNAS_NUMERICAS
    )

    salida = salida[
        (salida["superficie_sembrada"] > 0)
        & (salida["rendimiento"] > 0)
    ]

    salida["fuente"] = "SIAP-DGSIAP Datos Abiertos"

    columnas_finales = [
        "estado",
        "municipio",
        "cultivo",
        "anio",
        "ciclo",
        "modalidad",
        "superficie_sembrada",
        "superficie_cosechada",
        "superficie_siniestrada",
        "produccion_ton",
        "rendimiento",
        "precio_medio_rural",
        "fuente",
    ]

    salida = salida[columnas_finales]

    print(f"Registros válidos: {len(salida):,}")
    print(f"Estados encontrados: {salida['estado'].nunique()}")
    print(f"Municipios encontrados: {salida['municipio'].nunique()}")

    return salida


def principal():
    try:
        urls = obtener_urls()
    except Exception as error:
        raise SystemExit(
            f"No fue posible consultar el portal SIAP: {error}"
        )

    if not urls:
        raise SystemExit(
            "No se encontraron enlaces de descarga en el portal SIAP."
        )

    sesion = requests.Session()
    sesion.headers.update(
        {"User-Agent": "AgroPredictAI/1.0 (proyecto académico)"}
    )

    conjuntos = []

    for anio, url in urls:
        try:
            datos = procesar_anio(anio, url, sesion)

            if datos is not None and not datos.empty:
                conjuntos.append(datos)

        except Exception as error:
            print(f"No se pudo procesar {anio}: {error}")

    if not conjuntos:
        raise SystemExit(
            "No se obtuvo información válida. Revisa la conexión y "
            "la estructura de los archivos publicados por el SIAP."
        )

    final = pd.concat(conjuntos, ignore_index=True)

    final = final.drop_duplicates()

    final = final.sort_values(
        ["estado", "municipio", "cultivo", "anio"]
    )

    final.to_csv(
        SALIDA,
        index=False,
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 55)
    print("DESCARGA Y PREPARACIÓN TERMINADA")
    print("=" * 55)
    print(f"Archivo generado: {SALIDA}")
    print(f"Registros: {len(final):,}")
    print(f"Estados: {final['estado'].nunique()}")
    print(f"Municipios: {final['municipio'].nunique()}")
    print(f"Cultivos: {final['cultivo'].nunique()}")
    print(f"Años: {final['anio'].min()} a {final['anio'].max()}")

    print("\nEstados disponibles:")
    print(
        final.groupby("estado")["municipio"]
        .nunique()
        .sort_values(ascending=False)
        .to_string()
    )

    print("\nNo se agregaron registros sintéticos.")


if __name__ == "__main__":
    principal()
