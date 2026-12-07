
from pathlib import Path
import sys
import gc

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


BASE = Path(__file__).resolve().parent
CSV = BASE / "datos_agricolas.csv"
MODELO = BASE / "modelo_agricola.pkl"

MAX_ENTRENAMIENTO = 50000
MAX_PRUEBA = 15000

CATEGORICAS = [
    "estado",
    "municipio",
    "cultivo",
    "ciclo",
    "modalidad",
]

NUMERICAS = [
    "superficie_sembrada",
]

FEATURES = CATEGORICAS + NUMERICAS

CLASES = {
    0: "Rendimiento favorable",
    1: "Rendimiento moderado",
    2: "Rendimiento bajo",
}


def crear_umbral_por_cultivo(df):
    global_p33 = float(df["rendimiento"].quantile(1 / 3))
    global_p66 = float(df["rendimiento"].quantile(2 / 3))

    umbrales = {}

    for cultivo, grupo in df.groupby("cultivo"):
        if len(grupo) >= 9:
            p33, p66 = grupo["rendimiento"].quantile(
                [1 / 3, 2 / 3]
            ).tolist()
        else:
            p33, p66 = global_p33, global_p66

        umbrales[cultivo] = {
            "p33": float(p33),
            "p66": float(p66),
        }

    return umbrales, {
        "p33": global_p33,
        "p66": global_p66,
    }


def asignar_clases(df, umbrales, globales):
    p33 = df["cultivo"].map(
        lambda c: umbrales.get(c, globales)["p33"]
    ).to_numpy()

    p66 = df["cultivo"].map(
        lambda c: umbrales.get(c, globales)["p66"]
    ).to_numpy()

    rendimiento = df["rendimiento"].to_numpy()

    return np.select(
        [
            rendimiento <= p33,
            rendimiento <= p66,
        ],
        [2, 1],
        default=0,
    ).astype("int8")


def crear_catalogos(df):
    municipios_por_estado = {}
    cultivos_por_ubicacion = {}

    for estado, grupo_estado in df.groupby("estado"):
        municipios = sorted(
            grupo_estado["municipio"].unique().tolist()
        )

        municipios_por_estado[estado] = municipios

        for municipio, grupo_municipio in grupo_estado.groupby("municipio"):
            clave = f"{estado}|{municipio}"

            cultivos_por_ubicacion[clave] = sorted(
                grupo_municipio["cultivo"].unique().tolist()
            )

    return municipios_por_estado, cultivos_por_ubicacion


def crear_pipeline(tipo):
    transformador = ColumnTransformer(
        transformers=[
            (
                "categoricas",
                OneHotEncoder(
                    handle_unknown="ignore",
                    dtype=np.float32,
                ),
                CATEGORICAS,
            ),
            (
                "numericas",
                "passthrough",
                NUMERICAS,
            ),
        ]
    )

    if tipo == "regresion":
        algoritmo = RandomForestRegressor(
            n_estimators=60,
            max_depth=16,
            min_samples_leaf=4,
            max_features="sqrt",
            random_state=42,
            n_jobs=2,
            verbose=1,
        )
    else:
        algoritmo = RandomForestClassifier(
            n_estimators=50,
            max_depth=16,
            min_samples_leaf=4,
            max_features="sqrt",
            class_weight="balanced",
            random_state=42,
            n_jobs=2,
            verbose=1,
        )

    return Pipeline([
        ("preprocesamiento", transformador),
        ("modelo", algoritmo),
    ])


def seleccionar_muestra(df):
    partes = []

    for _, grupo in df.groupby("cultivo", sort=False):
        cantidad = min(len(grupo), 20)

        partes.append(
            grupo.sample(
                n=cantidad,
                random_state=42,
            )
        )

    muestra = pd.concat(partes)

    if len(muestra) > MAX_ENTRENAMIENTO:
        muestra = muestra.sample(
            n=MAX_ENTRENAMIENTO,
            random_state=42,
        )

    elif len(muestra) < MAX_ENTRENAMIENTO:
        restantes = df.drop(index=muestra.index)

        cantidad = min(
            MAX_ENTRENAMIENTO - len(muestra),
            len(restantes),
        )

        if cantidad > 0:
            adicionales = restantes.sample(
                n=cantidad,
                random_state=42,
            )

            muestra = pd.concat([
                muestra,
                adicionales,
            ])

    return muestra.sample(
        frac=1,
        random_state=42,
    ).reset_index(drop=True)


def main():
    if not CSV.exists():
        sys.exit("No se encontró datos_agricolas.csv.")

    columnas = [
        "estado",
        "municipio",
        "cultivo",
        "anio",
        "ciclo",
        "modalidad",
        "superficie_sembrada",
        "rendimiento",
    ]

    print("Leyendo datos agrícolas nacionales...")

    df = pd.read_csv(
        CSV,
        encoding="utf-8-sig",
        usecols=lambda c: c in columnas,
        low_memory=False,
    )

    faltantes = [
        c for c in columnas
        if c not in df.columns
    ]

    if faltantes:
        sys.exit(f"Faltan columnas en el CSV: {faltantes}")

    print(f"Registros leídos: {len(df):,}")

    print("\nLimpiando registros...")

    df["anio"] = pd.to_numeric(
        df["anio"],
        errors="coerce",
    )

    df["superficie_sembrada"] = pd.to_numeric(
        df["superficie_sembrada"],
        errors="coerce",
    )

    df["rendimiento"] = pd.to_numeric(
        df["rendimiento"],
        errors="coerce",
    )

    df = df.dropna(
        subset=[
            "estado",
            "municipio",
            "cultivo",
            "anio",
            "superficie_sembrada",
            "rendimiento",
        ]
    ).copy()

    for columna in CATEGORICAS:
        df[columna] = (
            df[columna]
            .fillna("No especificado")
            .astype(str)
            .str.strip()
        )

    df = df[
        (df["superficie_sembrada"] > 0)
        & (df["rendimiento"] > 0)
        & (df["anio"] >= 2000)
    ].copy()

    df = df[
        df["estado"].str.upper() != "NACIONAL"
    ].copy()

    df["anio"] = df["anio"].astype(int)

    if len(df) < 100:
        sys.exit("No hay suficientes registros agrícolas válidos.")

    print(f"Registros válidos: {len(df):,}")
    print(f"Estados: {df['estado'].nunique()}")
    print(f"Municipios: {df.groupby(['estado', 'municipio']).ngroups:,}")
    print(f"Cultivos: {df['cultivo'].nunique():,}")
    print(f"Años: {df['anio'].min()} - {df['anio'].max()}")

    print("\nCreando catálogos nacionales...")

    municipios_por_estado, cultivos_por_ubicacion = crear_catalogos(df)

    estados = sorted(municipios_por_estado.keys())

    cultivos = sorted(
        df["cultivo"].unique().tolist()
    )

    ciclos = sorted(
        df["ciclo"].unique().tolist()
    )

    modalidades = sorted(
        df["modalidad"].unique().tolist()
    )

    ultimo_anio = int(df["anio"].max())

    print("\nSeparando datos por año...")

    entrenamiento_completo = df[
        df["anio"] < ultimo_anio
    ].copy()

    prueba_completa = df[
        df["anio"] == ultimo_anio
    ].copy()

    if len(entrenamiento_completo) < 100 or len(prueba_completa) < 30:
        sys.exit(
            "No hay suficientes datos para realizar una evaluación temporal. "
            "Se necesita historia de varios años."
        )

    print(f"Años para entrenar: hasta {ultimo_anio - 1}")
    print(f"Año para evaluar: {ultimo_anio}")

    print("\nCalculando umbrales por cultivo...")

    umbrales, globales = crear_umbral_por_cultivo(
        entrenamiento_completo
    )

    print("\nSeleccionando muestra de entrenamiento...")

    entrenamiento = seleccionar_muestra(
        entrenamiento_completo
    )

    if len(prueba_completa) > MAX_PRUEBA:
        prueba = prueba_completa.sample(
            n=MAX_PRUEBA,
            random_state=42,
        )
    else:
        prueba = prueba_completa.copy()

    entrenamiento["clase"] = asignar_clases(
        entrenamiento,
        umbrales,
        globales,
    )

    prueba["clase"] = asignar_clases(
        prueba,
        umbrales,
        globales,
    )

    X_train = entrenamiento[FEATURES]
    y_train_reg = entrenamiento["rendimiento"]
    y_train_clf = entrenamiento["clase"]

    X_test = prueba[FEATURES]
    y_test_reg = prueba["rendimiento"]
    y_test_clf = prueba["clase"]

    print(f"\nRegistros de entrenamiento: {len(X_train):,}")
    print(f"Registros de evaluación: {len(X_test):,}")

    print("\nDistribución de clases:")
    print(y_train_clf.value_counts().sort_index().to_dict())

    if y_train_clf.nunique() < 3:
        sys.exit(
            "La muestra no contiene las tres clases. "
            "Se necesita revisar la distribución de los datos."
        )

    del entrenamiento_completo, prueba_completa, df
    gc.collect()

    print("\nEntrenando modelo de rendimiento...")

    modelo_regresion = crear_pipeline("regresion")
    modelo_regresion.fit(X_train, y_train_reg)

    print("\nEvaluando rendimiento...")

    pred_reg = modelo_regresion.predict(X_test)

    mae = mean_absolute_error(
        y_test_reg,
        pred_reg,
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test_reg,
            pred_reg,
        )
    )

    r2 = r2_score(
        y_test_reg,
        pred_reg,
    )

    gc.collect()

    print("\nEntrenando clasificador agrícola...")

    modelo_clasificacion = crear_pipeline("clasificacion")
    modelo_clasificacion.fit(X_train, y_train_clf)

    print("\nEvaluando clasificación...")

    pred_clf = modelo_clasificacion.predict(X_test)

    accuracy = accuracy_score(
        y_test_clf,
        pred_clf,
    )

    print("\n" + "=" * 60)
    print("AGROPREDICT AI - EVALUACIÓN NACIONAL")
    print("=" * 60)

    print(f"Año de evaluación: {ultimo_anio}")
    print(f"Registros de entrenamiento: {len(X_train):,}")
    print(f"Registros de prueba: {len(X_test):,}")

    print("\nMODELO DE REGRESIÓN")

    print(f"MAE: {mae:.4f} toneladas/hectárea")
    print(f"RMSE: {rmse:.4f} toneladas/hectárea")
    print(f"R2: {r2:.4f}")

    print("\nMODELO DE CLASIFICACIÓN")

    print(f"Accuracy: {accuracy * 100:.2f}%")

    print(
        classification_report(
            y_test_clf,
            pred_clf,
            labels=[0, 1, 2],
            target_names=[
                CLASES[0],
                CLASES[1],
                CLASES[2],
            ],
            zero_division=0,
        )
    )

    print("Matriz de confusión:")

    print(
        confusion_matrix(
            y_test_clf,
            pred_clf,
            labels=[0, 1, 2],
        )
    )

    print("\nPreparando archivo del modelo...")

    bundle = {
        "version": 2,
        "regressor": modelo_regresion,
        "classifier": modelo_clasificacion,
        "features": FEATURES,
        "states": estados,
        "municipalities_by_state": municipios_por_estado,
        "crops_by_location": cultivos_por_ubicacion,
        "crops": cultivos,
        "cycles": ciclos,
        "modalities": modalidades,
        "thresholds_by_crop": umbrales,
        "global_thresholds": globales,
        "classes": CLASES,
        "trained_crops": sorted(
            entrenamiento["cultivo"].unique().tolist()
        ),
        "trained_locations": sorted(
            (
                entrenamiento["estado"]
                + "|"
                + entrenamiento["municipio"]
            ).unique().tolist()
        ),
        "last_year": ultimo_anio,
        "train_year_min": int(X_train.index.min()) if False else None,
        "test_year": ultimo_anio,
        "metrics": {
            "mae": float(mae),
            "rmse": float(rmse),
            "r2": float(r2),
            "accuracy": float(accuracy),
        },
        "source": "SIAP-DGSIAP Datos Abiertos",
    }

    print("\nGuardando modelo...")

    joblib.dump(
        bundle,
        MODELO,
        compress=3,
    )

    print("\n" + "=" * 60)
    print("AGROPREDICT AI ENTRENADO CORRECTAMENTE")
    print("=" * 60)
    print(f"Estados disponibles: {len(estados)}")
    print(f"Municipios disponibles: {sum(len(v) for v in municipios_por_estado.values()):,}")
    print(f"Cultivos disponibles: {len(cultivos)}")
    print(f"Modelo guardado en: {MODELO}")


if __name__ == "__main__":
    main()
