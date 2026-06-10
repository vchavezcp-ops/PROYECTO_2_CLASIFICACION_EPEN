import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Clasificación EPEN Junín 2025",
    page_icon="🧭",
    layout="wide"
)

@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_epen_clasificacion.joblib")

bundle = cargar_modelo()
modelo = bundle["model"]
features = bundle["features"]
features_numeric = bundle["features_numeric"]
features_categorical = bundle["features_categorical"]
default_values = bundle["default_values"]
category_options = bundle["category_options"]
pretty_labels = bundle["pretty_labels"]

st.title("🧭 Clasificación de informalidad laboral")
st.subheader("Modelo de clasificación con EPEN Junín 2025")

st.write(
    "Esta aplicación estima si una persona ocupada en Junín tiene mayor probabilidad "
    "de encontrarse en empleo informal, usando variables sociodemográficas y laborales "
    "de la EPEN 2025."
)

st.info(
    "Uso académico: la predicción es referencial y depende de los datos usados para entrenar "
    "el modelo. No constituye una clasificación oficial del INEI."
)

st.sidebar.header("Datos de entrada")

def label_option(variable, valor):
    valor = int(valor) if float(valor).is_integer() else valor

    if variable == "AREA":
        etiquetas = {1: "Urbana (1)", 2: "Rural (2)"}
        return etiquetas.get(valor, f"Código {valor}")

    if variable == "C207":
        etiquetas = {1: "Hombre (1)", 2: "Mujer (2)"}
        return etiquetas.get(valor, f"Código {valor}")

    if variable == "OCUP300":
        etiquetas = {
            1: "Ocupado/a (1)",
            2: "Desocupado/a cesante (2)",
            3: "Desocupado/a aspirante (3)",
            4: "No PEA (4)"
        }
        return etiquetas.get(valor, f"Código {valor}")

    return f"Código {valor}"

datos = {}

edad_default = int(default_values.get("C208", 35))
datos["C208"] = st.sidebar.slider(
    "Edad",
    min_value=14,
    max_value=90,
    value=max(14, min(90, edad_default)),
    step=1
)

horas_principal_default = int(default_values.get("C318_T", 40))
datos["C318_T"] = st.sidebar.slider(
    "Horas trabajadas en ocupación principal",
    min_value=0,
    max_value=120,
    value=max(0, min(120, horas_principal_default)),
    step=1
)

horas_total_default = int(default_values.get("whoraT", 42))
datos["whoraT"] = st.sidebar.slider(
    "Total de horas trabajadas",
    min_value=0,
    max_value=120,
    value=max(0, min(120, horas_total_default)),
    step=1
)

ingreso_default = float(default_values.get("INGTOT", 1130))
datos["INGTOT"] = st.sidebar.number_input(
    "Ingreso laboral mensual aproximado (S/)",
    min_value=0.0,
    max_value=30000.0,
    value=float(round(ingreso_default, 2)),
    step=50.0
)

st.sidebar.markdown("---")
st.sidebar.caption("Variables categóricas codificadas según la base EPEN")

for variable in features_categorical:
    opciones = category_options.get(variable, [])
    if not opciones:
        opciones = [default_values.get(variable, 1.0)]

    default_val = default_values.get(variable, opciones[0])
    try:
        default_index = opciones.index(default_val)
    except ValueError:
        default_index = 0

    datos[variable] = st.sidebar.selectbox(
        pretty_labels.get(variable, variable),
        options=opciones,
        index=default_index,
        format_func=lambda x, v=variable: label_option(v, x)
    )

entrada = pd.DataFrame([[datos[col] for col in features]], columns=features)

st.markdown("### Datos ingresados")
st.dataframe(entrada, use_container_width=True)

if st.button("Clasificar condición laboral"):
    prediccion = int(modelo.predict(entrada)[0])
    probabilidad = float(modelo.predict_proba(entrada)[0][1])

    col1, col2 = st.columns(2)

    with col1:
        if prediccion == 1:
            st.error("Resultado estimado: Mayor probabilidad de empleo informal")
        else:
            st.success("Resultado estimado: Mayor probabilidad de empleo formal/no informal")

    with col2:
        st.metric(
            "Probabilidad estimada de informalidad",
            f"{probabilidad * 100:.2f}%"
        )

    st.markdown("### Interpretación")
    if probabilidad >= 0.70:
        st.write(
            "El modelo identifica una probabilidad alta de informalidad laboral. "
            "Este resultado puede estar asociado a la combinación de categoría ocupacional, "
            "ingreso, horas trabajadas, área de residencia y demás variables laborales."
        )
    elif probabilidad >= 0.40:
        st.write(
            "El modelo identifica una probabilidad intermedia de informalidad laboral. "
            "La clasificación puede cambiar si varían las características ingresadas."
        )
    else:
        st.write(
            "El modelo identifica una probabilidad baja de informalidad laboral. "
            "Esto sugiere mayor cercanía al grupo formal/no informal dentro de la muestra utilizada."
        )

with st.expander("Información del modelo"):
    st.write(f"**Mejor modelo seleccionado:** {bundle['best_model_name']}")
    st.write("**Variable objetivo:** informalidad laboral codificada en 0 y 1.")
    st.write("**Definición usada:** 1 = empleo informal; 0 = empleo formal/no informal.")
    st.write("**Métricas comparativas:**")
    st.dataframe(pd.DataFrame(bundle["metrics"]), use_container_width=True)

    st.write("**Importancia de variables:**")
    st.dataframe(pd.DataFrame(bundle["importance"]), use_container_width=True)

    try:
        st.image("grafico_importancia_variables_clasificacion.png")
    except Exception:
        pass