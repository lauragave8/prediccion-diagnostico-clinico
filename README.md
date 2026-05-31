# Predicción de diagnóstico clínico (clasificación supervisada)

Pipeline de **aprendizaje supervisado** para predecir si un tumor es **maligno
o benigno**, con foco en lo que de verdad importa en un problema clínico: no la
exactitud global, sino la **sensibilidad (recall) sobre la clase peligrosa** y
una evaluación honesta, sin fuga de datos.

> Proyecto orientado a mostrar **rigor metodológico de modelado supervisado**:
> protocolo de validación, comparación de modelos, métricas adecuadas al
> contexto y explicabilidad. (Complementa mi proyecto de
> [segmentación no supervisada](https://github.com/lauragave8/segmentacion-clientes-famd).)

---

## Por qué este enfoque

En salud, un falso negativo (decir "benigno" a un tumor maligno) es mucho más
costoso que un falso positivo. Por eso:

- La **clase positiva es "maligno"** y se vigila el **recall** sobre ella, no
  solo el *accuracy*.
- El conjunto de **test se retiene** desde el inicio y no se toca hasta la
  evaluación final.
- Todo el preprocesamiento va **dentro de un `Pipeline`** → cero fuga de datos
  entre entrenamiento y validación.

**Datos:** Breast Cancer Wisconsin (incluido en scikit-learn) — 569 muestras,
30 variables numéricas, 37,3% malignos.

## Metodología

1. **Split estratificado** train/test (75/25).
2. **Pipeline** con estandarización + modelo (sin fuga de datos).
3. **Comparación de 3 modelos** por validación cruzada estratificada (5-fold),
   métrica ROC-AUC: Regresión Logística, Random Forest, Gradient Boosting.
4. **Selección** del mejor y **evaluación en el test retenido**: ROC-AUC,
   matriz de confusión y precision/recall/F1 por clase.
5. **Explicabilidad**: importancia de variables por **permutación** (agnóstica
   al modelo).

## Resultados

| Modelo | ROC-AUC (CV 5-fold) |
|---|---|
| **Regresión logística** | **0.991 ± 0.009** |
| Random Forest | 0.988 ± 0.010 |
| Gradient Boosting | 0.986 ± 0.007 |

**Mejor modelo: Regresión logística** — en el test retenido: **ROC-AUC = 0.996**,
*accuracy* = 0.965, y **recall en maligno = 0.925**.

> **Lectura crítica:** un recall de 0,925 en maligno significa que ~7% de los
> malignos se clasifican como benignos. En un despliegue clínico real
> **bajaría el umbral de decisión** para subir ese recall (a costa de más
> falsos positivos), porque el error costoso es no detectar. El modelo entrega
> probabilidades, así que el umbral es una palanca de negocio, no algo fijo.

| Comparación de modelos (CV) | Curvas ROC (test) |
|---|---|
| ![Comparación](figuras/01_comparacion_modelos.png) | ![ROC](figuras/02_roc_test.png) |

| Matriz de confusión | Importancia de variables |
|---|---|
| ![Matriz](figuras/03_matriz_confusion.png) | ![Importancia](figuras/04_importancia_variables.png) |

## Cómo ejecutarlo

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python modelo.py   # genera figuras/ y resultados/
```

> Reproducible (`random_state=42`). El dataset viene con scikit-learn, sin
> descargas.

## Stack

`Python` · `scikit-learn` (Pipeline, StratifiedKFold, permutation_importance) ·
`pandas` · `matplotlib`

---

**Laura Gallego Vélez** — Científica / Analista de Datos
[LinkedIn](https://www.linkedin.com/in/laura-gallego-v%C3%A9lez-445285138/) · [GitHub](https://github.com/lauragave8)
