
import os
import json
import joblib
import pandas as pd
import streamlit as st
from pathlib import Path
from openai import OpenAI

# Configuración de la página
st.set_page_config(
    page_title='Riesgo actuarial',
    layout='centered'
)

st.title(
    'Predicción de riesgo actuarial - '
    'Linda Rosibel Medina Lanza - UTH - '
    'Computación en la nube'
)

BASE_DIR = Path(__file__).resolve().parent


# Buscar archivos del proyecto
def buscar_archivo(nombre):
    rutas = [
        BASE_DIR / nombre,
        BASE_DIR / 'models' / nombre
    ]

    for ruta in rutas:
        if ruta.exists():
            return ruta

    raise FileNotFoundError(f'No se encontró {nombre}')


# Cargar modelo y metadatos
@st.cache_resource
def cargar_modelo():

    pkl = buscar_archivo('kmeans_riesgo_actuarial.pkl')
    meta = buscar_archivo('model_metadata.json')

    modelo = joblib.load(pkl)

    with open(meta, encoding='utf-8') as f:
        metadata = json.load(f)

    return modelo, metadata


# Cargar base de datos
@st.cache_data
def cargar_base():

    csv = buscar_archivo('insurance.csv')

    return pd.read_csv(csv)


# Cargar archivos
try:

    modelo, metadata = cargar_modelo()
    df = cargar_base()

except Exception as e:

    st.error(f'Error al cargar los archivos: {e}')
    st.stop()


# Mapa de clasificación del riesgo
mapa = {
    int(k): v
    for k, v in metadata['kmeans']['mapa_riesgo'].items()
}

st.caption(metadata['proyecto'])


# Formulario de ingreso de datos
with st.form('datos'):

    col1, col2 = st.columns(2)

    age = col1.number_input(
        'Edad', 18, 100, 35
    )

    sex = col2.selectbox(
        'Sexo', sorted(df['sex'].unique())
    )

    bmi = col1.number_input(
        'BMI', 10.0, 60.0, 28.0
    )

    children = col2.number_input(
        'Hijos', 0, 10, 1
    )

    smoker = col1.selectbox(
        'Fumador', sorted(df['smoker'].unique())
    )

    region = col2.selectbox(
        'Región', sorted(df['region'].unique())
    )

    charges = st.number_input(
        'Cargos médicos estimados',
        0.0,
        100000.0,
        12000.0
    )

    enviar = st.form_submit_button('Evaluar')


# Evaluar los datos ingresados
if enviar:

    cliente = pd.DataFrame([{
        'age': age,
        'sex': sex,
        'bmi': bmi,
        'children': children,
        'smoker': smoker,
        'region': region,
        'charges': charges
    }])

    cluster = int(modelo.predict(cliente)[0])

    riesgo = mapa.get(cluster, 'No definido')

    st.subheader(f'Riesgo actuarial: {riesgo}')

    st.write(f'Cluster asignado: {cluster}')

    if riesgo == 'Bajo':
        st.success('Clasificación de riesgo bajo.')

    elif riesgo == 'Medio':
        st.warning('Clasificación de riesgo medio.')

    elif riesgo == 'Alto':
        st.error('Clasificación de riesgo alto.')

    st.caption(
        'Resultado experimental basado en los grupos '
        'de costos médicos del conjunto de datos.'
    )

    # Obtener API Key de Groq
    api_key = os.getenv('GROQ_API_KEY', '')

    try:
        api_key = st.secrets.get(
            'GROQ_API_KEY', api_key
        )
    except Exception:
        pass

    # Generar explicación con inteligencia artificial
    if api_key:

        prompt = f'''
        Actúa como analista actuarial en un proyecto
        académico de computación en la nube.

        Explica brevemente el resultado obtenido y
        proporciona exactamente 3 recomendaciones
        prudentes en español.

        Datos del cliente:

        Edad: {age}
        Sexo: {sex}
        BMI: {bmi}
        Hijos: {children}
        Fumador: {smoker}
        Región: {region}
        Cargos médicos estimados: {charges}

        Resultado del modelo:

        Cluster: {cluster}
        Riesgo: {riesgo}

        Presenta la información de forma clara,
        organizada y fácil de comprender.

        Utiliza los siguientes encabezados:

        Breve explicación del resultado

        3 recomendaciones prudentes

        Aclara que es una clasificación académica
        basada en costos médicos y no una probabilidad
        validada de siniestros futuros.

        No inventes datos ni realices diagnósticos
        médicos o recomendaciones de primas.
        '''

        try:

            with st.spinner('Generando recomendaciones...'):

                client = OpenAI(
                    api_key=api_key,
                    base_url='https://api.groq.com/openai/v1'
                )

                respuesta = client.chat.completions.create(
                    model='openai/gpt-oss-20b',
                    messages=[
                        {
                            'role': 'system',
                            'content': (
                                'Eres un asistente de '
                                'análisis actuarial académico.'
                            )
                        },
                        {
                            'role': 'user',
                            'content': prompt
                        }
                    ]
                )

                texto = respuesta.choices[0].message.content

                st.info(texto)

        except Exception:

            st.warning(
                'No fue posible generar las recomendaciones. '
                'Verifique la configuración de Groq.'
            )

    else:

        st.warning(
            'Agregue GROQ_API_KEY en los secretos '
            'de Streamlit para generar las recomendaciones.'
        )


# Mostrar base de datos
st.divider()

st.write('Vista rápida de la base principal')

st.dataframe(
    df.head(20),
    use_container_width=True
)
