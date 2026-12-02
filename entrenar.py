from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE = Path(__file__).resolve().parent
CSV = BASE / "datos_agricolas.csv"
MODELO = BASE / "modelo_agricola.pkl"
NUMERICAS = ["superficie_sembrada", "superficie_cosechada", "superficie_siniestrada", "precio_medio_rural"]
CATEGORICAS = ["cultivo", "ciclo", "modalidad"]
FEATURES = CATEGORICAS + NUMERICAS


def preparar_etiquetas(df: pd.DataFrame) -> tuple[pd.DataFrame, str, dict]:
    """Crea 3 niveles usando terciles de rendimiento.

    Si hay suficiente historia por cultivo (>=9 filas), calcula los terciles
    dentro de cada cultivo. Si no, usa terciles globales del conjunto de Sinaloa.
    El modo global permite entrenar cuando el CSV contiene pocos años o pocos
    registros por cultivo; la interpretación será comparativa entre cultivos.
    """
    conteos_cultivo = df.groupby("cultivo").size().sort_values(ascending=False)
    cultivos_con_historia = int((conteos_cultivo >= 9).sum())

    if cultivos_con_historia > 0:
        partes = []
        for cultivo, grupo in df.groupby("cultivo", dropna=False):
            g = grupo.copy()
            if len(g) >= 9:
                p33, p66 = g["rendimiento"].quantile([1/3, 2/3]).tolist()
            else:
                # Los cultivos con pocas observaciones usan el referente general.
                p33, p66 = df["rendimiento"].quantile([1/3, 2/3]).tolist()
            g["estado_cultivo"] = np.select(
                [g["rendimiento"] <= p33, g["rendimiento"] <= p66],
                [2, 1], default=0
            ).astype(int)
            partes.append(g)
        resultado = pd.concat(partes, ignore_index=True)
        metodo = "Terciles por cultivo cuando hay >=9 registros; terciles globales para cultivos con menos registros"
    else:
        p33, p66 = df["rendimiento"].quantile([1/3, 2/3]).tolist()
        resultado = df.copy()
        resultado["estado_cultivo"] = np.select(
            [resultado["rendimiento"] <= p33, resultado["rendimiento"] <= p66],
            [2, 1], default=0
        ).astype(int)
        metodo = "Terciles globales de rendimiento (ningún cultivo alcanza 9 registros)"

    umbrales = {"p33": float(df["rendimiento"].quantile(1/3)),
                "p66": float(df["rendimiento"].quantile(2/3))}
    return resultado, metodo, umbrales


def main():
    if not CSV.exists():
        sys.exit("No existe datos_agricolas.csv. Ejecuta primero: python preparar_datos.py")

    df = pd.read_csv(CSV, encoding="utf-8-sig")
    print(f"Registros leídos del CSV: {len(df):,}")
    print("Columnas detectadas:", ", ".join(df.columns.astype(str)))

    requeridas = FEATURES + ["rendimiento"]
    faltantes = [c for c in requeridas if c not in df.columns]
    if faltantes:
        sys.exit(f"Faltan columnas en datos_agricolas.csv: {faltantes}. Ejecuta preparar_datos.py nuevamente.")

    df = df.dropna(subset=requeridas).copy()
    for col in NUMERICAS + ["rendimiento"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=NUMERICAS + ["rendimiento"])
    for col in CATEGORICAS:
        df[col] = df[col].astype(str).str.strip()
    df = df[(df["superficie_sembrada"] > 0) & (df["rendimiento"] > 0)]

    if len(df) < 30:
        sys.exit(f"Solo hay {len(df)} registros válidos. Se requieren al menos 30; ejecuta preparar_datos.py para descargar más años SIAP.")

    print("\nRegistros por cultivo (10 principales):")
    print(df.groupby("cultivo").size().sort_values(ascending=False).head(10).to_string())

    df, metodo_etiquetado, umbrales = preparar_etiquetas(df)
    X, y = df[FEATURES], df["estado_cultivo"]
    conteos = y.value_counts().reindex([0, 1, 2], fill_value=0)
    print("\nMétodo de etiquetado:", metodo_etiquetado)
    print("Umbrales globales de rendimiento (ton/ha):", umbrales)
    print("Distribución de clases:", conteos.to_dict())

    if (conteos < 5).any():
          sys.exit(
            "No hay suficientes ejemplos para una división estratificada 80/20. "
            f"Se necesitan al menos 5 registros por clase; distribución actual: {conteos.to_dict()}. "
            "Descarga más años o amplía la cobertura de cultivos/municipios."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    transformador = ColumnTransformer([
        ("categoricas", OneHotEncoder(handle_unknown="ignore"), CATEGORICAS),
        ("numericas", "passthrough", NUMERICAS),
    ])
    pipeline = Pipeline([
        ("preprocesamiento", transformador),
        ("clasificador", RandomForestClassifier(
            n_estimators=400, min_samples_leaf=2,
            class_weight="balanced", random_state=42, n_jobs=-1
        )),
    ])
    pipeline.fit(X_train, y_train)
    pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, pred)

    print("\n" + "=" * 60)
    print("AGROPREDICT AI | EVALUACIÓN DEL MODELO")
    print(f"Registros utilizados: {len(df):,}")
    print(f"Cultivos distintos: {df['cultivo'].nunique()}")
    print(f"Años incluidos: {df['anio'].min()}–{df['anio'].max()}" if "anio" in df.columns else "Años: no disponibles")
    print(f"Distribución de clases: {conteos.to_dict()}")
    print(f"🎯 Accuracy: {accuracy * 100:.2f}%")
    print("\nReporte de clasificación:")
    print(classification_report(y_test, pred, labels=[0, 1, 2],
          target_names=["Favorable", "Moderado", "Bajo"], zero_division=0))
    print("Matriz de confusión:")
    print(confusion_matrix(y_test, pred, labels=[0, 1, 2]))
    if accuracy < 0.80:
        print("ADVERTENCIA: Accuracy inferior al 80%. No se debe falsear; mejora datos y validación.")

    bundle = {
        "model": pipeline,
        "features": FEATURES,
        "numeric_features": NUMERICAS,
        "categorical_features": CATEGORICAS,
        "crops": sorted(df["cultivo"].unique().tolist()),
        "cycles": sorted(df["ciclo"].unique().tolist()),
        "modalities": sorted(df["modalidad"].unique().tolist()),
        "ranges": {c: {"min": float(df[c].quantile(0.01)),
                       "max": float(df[c].quantile(0.99)),
                       "median": float(df[c].median())} for c in NUMERICAS},
        "accuracy": float(accuracy),
        "classes": {0: "Rendimiento favorable", 1: "Rendimiento moderado", 2: "Rendimiento bajo"},
        "source": "SIAP-DGSIAP Datos Abiertos; Sinaloa",
        "label_method": metodo_etiquetado,
        "yield_thresholds_global": umbrales,
    }
    joblib.dump(bundle, MODELO)
    print(f"\nModelo exportado correctamente: {MODELO}")


if __name__ == "__main__":
    main()