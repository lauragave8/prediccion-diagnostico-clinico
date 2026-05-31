"""
Predicción de diagnóstico clínico (tumor maligno vs. benigno)
=============================================================

Pipeline de clasificación **supervisada** con énfasis en lo que de verdad
importa en un problema clínico: no la exactitud global, sino la **sensibilidad
(recall) sobre la clase peligrosa** (tumor maligno), evaluada con un protocolo
honesto:

    1. Separación train/test estratificada (el test no se toca hasta el final).
    2. Preprocesamiento dentro de un Pipeline (sin fuga de datos).
    3. Comparación de 3 modelos por validación cruzada (ROC-AUC).
    4. Selección del mejor y evaluación en el test retenido:
       ROC-AUC, matriz de confusión y precision/recall/F1 por clase.
    5. Explicabilidad: importancia de variables por permutación.

Dataset: Breast Cancer Wisconsin (incluido en scikit-learn, sin descarga).
Clase positiva = **maligno** (lo costoso de no detectar).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay,
                             classification_report, confusion_matrix,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
ACCENT = "#0f6e7a"
BASE = Path(__file__).parent
FIG = BASE / "figuras"
OUT = BASE / "resultados"
FIG.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)


def cargar():
    data = load_breast_cancer(as_frame=True)
    X = data.data
    # sklearn: target 0 = maligno, 1 = benigno. Definimos positivo = maligno.
    y = (data.target == 0).astype(int)
    print(f"Muestras: {len(X)} · variables: {X.shape[1]} · "
          f"malignos: {y.sum()} ({y.mean():.1%})")
    return X, y


def modelos():
    return {
        "Regresión logística": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=5000, random_state=RANDOM_STATE)),
        ]),
        "Random Forest": Pipeline([
            ("clf", RandomForestClassifier(
                n_estimators=300, random_state=RANDOM_STATE)),
        ]),
        "Gradient Boosting": Pipeline([
            ("clf", GradientBoostingClassifier(random_state=RANDOM_STATE)),
        ]),
    }


def comparar_cv(models, X_tr, y_tr):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    filas = []
    for nombre, pipe in models.items():
        scores = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc")
        filas.append({"modelo": nombre, "roc_auc_cv": scores.mean(),
                      "std": scores.std()})
        print(f"  {nombre:22s} ROC-AUC CV = {scores.mean():.4f} ± {scores.std():.4f}")
    tabla = pd.DataFrame(filas).sort_values("roc_auc_cv", ascending=False)

    plt.figure(figsize=(7, 4))
    plt.barh(tabla["modelo"], tabla["roc_auc_cv"],
             xerr=tabla["std"], color=ACCENT, alpha=.85)
    plt.xlim(0.95, 1.0)
    plt.xlabel("ROC-AUC (validación cruzada 5-fold)")
    plt.title("Comparación de modelos · validación cruzada")
    plt.tight_layout()
    plt.savefig(FIG / "01_comparacion_modelos.png", dpi=150)
    plt.close()
    return tabla


def evaluar(models, mejor, X_tr, X_te, y_tr, y_te):
    # ROC de todos los modelos sobre el test
    fig, ax = plt.subplots(figsize=(6.5, 6))
    for nombre, pipe in models.items():
        pipe.fit(X_tr, y_tr)
        RocCurveDisplay.from_estimator(pipe, X_te, y_te, ax=ax, name=nombre)
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    ax.set_title("Curvas ROC sobre el test retenido")
    plt.tight_layout()
    plt.savefig(FIG / "02_roc_test.png", dpi=150)
    plt.close()

    pipe = models[mejor]
    y_pred = pipe.predict(X_te)
    y_proba = pipe.predict_proba(X_te)[:, 1]
    auc = roc_auc_score(y_te, y_proba)
    reporte = classification_report(
        y_te, y_pred, target_names=["benigno", "maligno"], digits=3)
    print(f"\n== Mejor modelo: {mejor} ==\nROC-AUC test = {auc:.4f}\n{reporte}")

    cm = confusion_matrix(y_te, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=["benigno", "maligno"]).plot(
        cmap="BuGn", colorbar=False)
    plt.title(f"Matriz de confusión · {mejor}")
    plt.tight_layout()
    plt.savefig(FIG / "03_matriz_confusion.png", dpi=150)
    plt.close()
    return auc, reporte, cm


def explicar(pipe, X_te, y_te, mejor):
    r = permutation_importance(pipe, X_te, y_te, n_repeats=20,
                               random_state=RANDOM_STATE, scoring="roc_auc")
    imp = (pd.Series(r.importances_mean, index=X_te.columns)
           .sort_values(ascending=False).head(12))
    plt.figure(figsize=(7, 5))
    plt.barh(imp.index[::-1], imp.values[::-1], color=ACCENT, alpha=.85)
    plt.xlabel("Caída de ROC-AUC al permutar (importancia)")
    plt.title(f"Top variables · {mejor} (importancia por permutación)")
    plt.tight_layout()
    plt.savefig(FIG / "04_importancia_variables.png", dpi=150)
    plt.close()
    return imp


def main():
    X, y = cargar()
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE)
    print(f"\nTrain: {len(X_tr)} · Test (retenido): {len(X_te)}")

    models = modelos()
    print("\n== Validación cruzada (selección de modelo) ==")
    tabla = comparar_cv(models, X_tr, y_tr)
    mejor = tabla.iloc[0]["modelo"]

    auc, reporte, cm = evaluar(models, mejor, X_tr, X_te, y_tr, y_te)
    imp = explicar(models[mejor], X_te, y_te, mejor)

    with open(OUT / "resultados.md", "w") as f:
        f.write("# Resultados\n\n## Comparación de modelos (ROC-AUC, CV 5-fold)\n\n")
        f.write(tabla.round(4).to_markdown(index=False))
        f.write(f"\n\n## Mejor modelo: **{mejor}** — ROC-AUC test = **{auc:.4f}**\n\n")
        f.write("```\n" + reporte + "\n```\n\n")
        f.write("## Top variables (importancia por permutación)\n\n")
        f.write(imp.round(4).to_frame("importancia").to_markdown())
    print("\nFiguras en figuras/ · resultados en resultados/")


if __name__ == "__main__":
    main()
