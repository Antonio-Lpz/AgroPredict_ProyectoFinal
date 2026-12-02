from __future__ import annotations
import io, re, zipfile, unicodedata
from pathlib import Path
from urllib.parse import urljoin
import requests
import pandas as pd

URL_PORTAL = "https://nube.agricultura.gob.mx/datosAbiertos/Agricola.php"
URL_2025 = "https://nube.agricultura.gob.mx/index.php?ANIO=2025&view=10AE434F-A2158368-A120BC5A-EDF4AFAA"
SALIDA = Path(__file__).with_name("datos_agricolas.csv")
ANIOS_MIN = 2003


def normalizar(texto: object) -> str:
    s = str(texto).strip().lower()
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", "", s)


def localizar_columnas(df: pd.DataFrame) -> dict[str, str]:
    """Mapea encabezados SIAP antiguos y nuevos sin confundir Idestado con Nomestado."""
    cols = {normalizar(c): c for c in df.columns}
    alias = {
        # Priorizar nombres descriptivos; nunca elegir Idestado como nombre del estado.
        "estado": ["nomestado", "estado", "entidad", "entidadfederativa"],
        "municipio": ["nommunicipio", "municipio"],
        "cultivo": ["nomcultivo", "cultivo", "producto"],
"anio": ["anio", "ano", "cicloagricola"],
        "ciclo": ["nomcicloproductivo", "nomciclo", "ciclo", "cicloproductivo"],
        "modalidad": ["nommodalidad", "modalidad", "modalidadhidrica"],
        "superficie_sembrada": ["sembrada", "superficiesembrada", "sembradaha"],
        "superficie_cosechada": ["cosechada", "superficiecosechada", "cosechadaha"],
        "superficie_siniestrada": ["siniestrada", "superficiesiniestrada", "siniestradaha"],
        "produccion_ton": ["volumenproduccion", "produccionton", "produccion"],
        "rendimiento": ["rendimiento", "rendimientotonha"],
        # En los archivos oficiales el campo suele llamarse simplemente Precio.
        "precio_medio_rural": ["preciomediorural", "preciomedioruralpesoston", "pmr", "precio"],
    }
    found = {}
    for destino, opciones in alias.items():
        for opcion in opciones:
            if opcion in cols:
                found[destino] = cols[opcion]
                break
    return found


def leer_archivo(contenido: bytes) -> pd.DataFrame:
    if contenido[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(contenido)) as z:
            candidatos = [n for n in z.namelist() if n.lower().endswith((".csv", ".txt"))]
            if not candidatos:
                raise ValueError("El ZIP no contiene CSV/TXT")
            contenido = z.read(candidatos[0])
    errores = []
    for encoding in ("utf-8-sig", "latin1"):
        try:
            return pd.read_csv(io.BytesIO(contenido), sep=None, engine="python", encoding=encoding)
        except Exception as exc:
            errores.append(str(exc))
    raise ValueError("No se pudo interpretar el archivo: " + " | ".join(errores))


def obtener_urls() -> list[tuple[int, str]]:
    print("Consultando el catálogo oficial DGSIAP...")
    r = requests.get(URL_PORTAL, timeout=60, headers={"User-Agent": "AgroPredictAI/1.0"})
    r.raise_for_status()
    html = r.text
    encontrados = {}
    # Enlaces anuales de descarga que el portal publica en sus anclas.
    for href in re.findall(r'''href=["']([^"']*ANIO=\d+[^"']*)["']''', html, flags=re.I):
        url = urljoin(URL_PORTAL, href.replace("&amp;", "&"))
        m = re.search(r"ANIO=(\d+)", url, re.I)
        if m:
            anio = int(m.group(1))
            if ANIOS_MIN <= anio <= 2025:
                encontrados[anio] = url
    encontrados.setdefault(2025, URL_2025)
    return sorted(encontrados.items())


def principal() -> None:
    urls = obtener_urls()
    sesiones = requests.Session()
    sesiones.headers.update({"User-Agent": "AgroPredictAI/1.0 (uso académico)"})
    normalizados = []
    for anio, url in urls:
        try:
            print(f"Descargando SIAP {anio}: {url}")
            resp = sesiones.get(url, timeout=120)
            resp.raise_for_status()
            df = leer_archivo(resp.content)
            mapa = localizar_columnas(df)
            requeridas = ["cultivo", "superficie_sembrada", "superficie_cosechada", "superficie_siniestrada", "produccion_ton", "rendimiento", "precio_medio_rural"]
            faltantes = [x for x in requeridas if x not in mapa]
            if faltantes:
                print(f"  Omitido: no se identificaron columnas {faltantes}. Encabezados: {list(df.columns)[:25]}")
                continue
            salida = pd.DataFrame()
            for campo, original in mapa.items():
                salida[campo] = df[original]
            if "estado" in mapa:
                estado = salida["estado"].astype(str).map(normalizar)
                mascara = estado.eq("sinaloa")
                # Algunos cierres recientes pueden incluir clave estatal en vez del nombre.
                if not mascara.any() and "Idestado" in df.columns:
                    id_estado = pd.to_numeric(df["Idestado"], errors="coerce")
                    mascara = id_estado.eq(25)  # Clave INEGI de Sinaloa
                salida = salida.loc[mascara].copy()
            elif "Idestado" in df.columns:
                id_estado = pd.to_numeric(df["Idestado"], errors="coerce")
                mascara = id_estado.eq(25)
                salida = pd.DataFrame({campo: df.loc[mascara, original] for campo, original in mapa.items()})
            else:
                print("  Omitido: el archivo no incluye nombre ni clave de estado para filtrar Sinaloa.")
                continue
            if salida.empty:
                muestra = df[mapa["estado"]].dropna().astype(str).unique()[:8] if "estado" in mapa else []
                print(f"  Sin registros de Sinaloa. Valores de estado observados: {list(muestra)}")
                continue
            if "anio" in salida:
                salida["anio"] = pd.to_numeric(salida["anio"], errors="coerce").fillna(anio).astype(int)
            else:
                salida["anio"] = anio
            for c in ["superficie_sembrada", "superficie_cosechada", "superficie_siniestrada", "produccion_ton", "rendimiento", "precio_medio_rural"]:
                salida[c] = pd.to_numeric(salida[c].astype(str).str.replace(",", "", regex=False), errors="coerce")
            if "municipio" not in salida: salida["municipio"] = "No especificado"
            if "ciclo" not in salida: salida["ciclo"] = "No especificado"
            if "modalidad" not in salida: salida["modalidad"] = "No especificado"
            salida["estado"] = "Sinaloa"
            salida["fuente"] = "SIAP-DGSIAP Datos Abiertos"
            normalizados.append(salida)
            print(f"  Registros Sinaloa: {len(salida):,}")
        except Exception as exc:
            print(f"  Error en {anio}: {exc}")
    if not normalizados:
        raise SystemExit("No se pudo descargar/normalizar ningún CSV. Consulta el portal SIAP y revisa la conexión.")
    final = pd.concat(normalizados, ignore_index=True)
    final = final.dropna(subset=["cultivo", "superficie_sembrada", "superficie_cosechada", "superficie_siniestrada", "produccion_ton", "rendimiento", "precio_medio_rural"])
    final = final[(final["rendimiento"] > 0) & (final["superficie_sembrada"] > 0)]
    final = final.drop_duplicates()
    final.to_csv(SALIDA, index=False, encoding="utf-8-sig")
    print(f"\nListo: {SALIDA}")
    print(f"Registros reales SIAP de Sinaloa: {len(final):,}")
    print(f"Años: {final['anio'].min()}–{final['anio'].max()}")
    print(f"Cultivos distintos: {final['cultivo'].nunique()}")
    print("No se añadieron filas sintéticas.")

if __name__ == "__main__":
    principal() 