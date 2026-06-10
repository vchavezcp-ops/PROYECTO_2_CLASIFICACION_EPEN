# Proyecto 2: Clasificación EPEN Junín 2025

## Título
Clasificación de informalidad laboral en Junín usando Machine Learning y Streamlit.

## Descripción
Este proyecto desarrolla un modelo de clasificación para estimar si una persona ocupada presenta mayor probabilidad de encontrarse en empleo informal, usando datos de la EPEN Junín 2025.

La variable objetivo fue recodificada en formato dicotómico:

- `1`: empleo informal.
- `0`: empleo formal/no informal.

## Base de datos
Se utiliza el archivo:

`12 Junin EPEN Anual 2025.csv`

## Variables predictoras

### Variables numéricas
- `C208`: edad.
- `C318_T`: horas trabajadas en la ocupación principal.
- `whoraT`: total de horas trabajadas.
- `INGTOT`: ingreso laboral mensual.

### Variables categóricas
- `AREA`
- `C207`
- `C310`
- `C317`
- `C330`
- `C376`
- `C377`
- `OCUP300`

## Modelos entrenados
- Random Forest Classifier.
- Gradient Boosting Classifier.

## Métricas utilizadas
- Accuracy.
- Precision.
- Recall.
- F1-score.
- ROC-AUC.

## Mejor modelo
El mejor modelo se selecciona según F1-score y ROC-AUC. En el entrenamiento realizado, el mejor modelo fue:

**Gradient Boosting Classifier**

## Archivos del proyecto
- `01_entrenamiento_clasificacion.ipynb`
- `app_streamlit.py`
- `generar_modelo_clasificacion.py`
- `modelo_epen_clasificacion.joblib`
- `metricas_clasificacion.csv`
- `importancia_variables_clasificacion.csv`
- `grafico_importancia_variables_clasificacion.png`
- `requirements.txt`
- `12 Junin EPEN Anual 2025.csv`

## Ejecución local

Instalar dependencias:

```bash
pip install -r requirements.txt
```

Ejecutar la aplicación:

```bash
streamlit run app_streamlit.py
```

## Nota académica
La clasificación es referencial y se usa con fines académicos. No constituye una clasificación oficial del INEI.