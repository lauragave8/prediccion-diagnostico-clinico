# Resultados

## Comparación de modelos (ROC-AUC, CV 5-fold)

| modelo              |   roc_auc_cv |    std |
|:--------------------|-------------:|-------:|
| Regresión logística |       0.9914 | 0.009  |
| Random Forest       |       0.9879 | 0.0095 |
| Gradient Boosting   |       0.9864 | 0.0071 |

## Mejor modelo: **Regresión logística** — ROC-AUC test = **0.9962**

```
              precision    recall  f1-score   support

     benigno      0.957     0.989     0.973        90
     maligno      0.980     0.925     0.951        53

    accuracy                          0.965       143
   macro avg      0.968     0.957     0.962       143
weighted avg      0.966     0.965     0.965       143

```

## Top variables (importancia por permutación)

|                      |   importancia |
|:---------------------|--------------:|
| worst symmetry       |        0.0097 |
| worst texture        |        0.0094 |
| worst concavity      |        0.0069 |
| mean concavity       |        0.0038 |
| mean concave points  |        0.0032 |
| worst concave points |        0.0031 |
| worst radius         |        0.0019 |
| worst area           |        0.0015 |
| worst perimeter      |        0.0015 |
| radius error         |        0.0014 |
| texture error        |        0.001  |
| worst smoothness     |        0.0008 |