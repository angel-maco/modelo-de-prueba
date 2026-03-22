import streamlit as st
import pandas as pd
from joblib import load
from sklearn.preprocessing import StandardScaler
#import pyautogui


# Cargar el modelo de regresión
regressor = load('modelo_rfchurn_tunning_v180.joblib')


# Cargar el encoder
#with open('encoderpipeline.pickle', 'rb') as f:
#    encoder = pickle.load(f)

# Inicializar variables
Edad = EdadPrimNac = 0.0
Regiones = "Lima"
NivelDeRiqueza  = "Medio"
ViolenciaEmocional = 0
NivelDeEducacion = "Medio"

# Streamlit app
st.title("Modelo de Clasificación")
st.markdown("##### Si colocas un valor negativo, aparecerá un error y no podrás completar otros campos. La predicción será incorrecta.")

# Sidebar para la entrada del usuario
st.sidebar.header("Campos a Evaluar")

# Entrada del usuario para RD_Spend
#Edad = st.sidebar.number_input("**Edad (Min=14, Max=49)**", min_value=14, max_value=49, value=float(Edad))
Edad = st.sidebar.number_input("**Edad (Min=14, Max=49)**", min_value=14, max_value=49, value=14, step=1)

# Entrada del usuario para Administration
#EdadPrimNac = st.sidebar.number_input("**EdadPrimNac (Min=11, Max=47)**", min_value=11, max_value=47.0, value=float(EdadPrimNac))
EdadPrimNac = st.sidebar.number_input("**Edad del Primer Nacimiento (Min=11, Max=47)**", min_value=11, max_value=47,  value=11,step=1)

# Entrada del usuario para State
st.sidebar.markdown("<h1 style='font-size: 24px;'>Region de origen</h1>", unsafe_allow_html=True)
Regiones = st.sidebar.selectbox("Región", 
                                ["Amazonas", "Ancash", "Apurimac", "Arequipa", "Ayacucho", "Cajamarca", "Callao", "Cusco", "Huancavelica", "Huanuco", "Ica", "Junin", "La Libertad","Lambayeque", "Lima", "Loreto", "Madre de Dios", "Moquegua", "Pasco", "Piura", "Puno", "San Martin", "Tacna", "Tumbes", "Ucayali"], 
                                index=["Amazonas", "Ancash", "Apurimac", "Arequipa", "Ayacucho", "Cajamarca", "Callao", "Cusco", "Huancavelica", "Huanuco", "Ica", "Junin", "La Libertad","Lambayeque", "Lima", "Loreto", "Madre de Dios", "Moquegua", "Pasco", "Piura", "Puno", "San Martin", "Tacna", "Tumbes", "Ucayali"].index(Regiones))

# Entrada del usuario para State
st.sidebar.markdown("<h1 style='font-size: 24px;'>Nivel de Riqueza</h1>", unsafe_allow_html=True)
NivelDeRiqueza = st.sidebar.selectbox("Nivel de Riqueza", ["Pobre", "Medio", "Rico", "Muy Pobre"], index=["Pobre", "Medio", "Rico", "Muy Pobre"].index(NivelDeRiqueza))

st.sidebar.markdown("<h1 style='font-size: 24px;'>Victima de violencia emocional</h1>", unsafe_allow_html=True)
ViolenciaEmocional = st.sidebar.selectbox("0:NO, 1:SI, 2:No sabe", [0, 1, 2], index=[0, 1, 2].index(ViolenciaEmocional))

st.sidebar.markdown("<h1 style='font-size: 24px;'>Nivel de educación</h1>", unsafe_allow_html=True)
NivelDeEducacion = st.sidebar.selectbox("Bajo = No sabe sin Educacion o Primaria Incompleta," \
"Medio = Primaria Completa, Secundaria Incompleta o Secundaria Completa, Alto = Superior Incompleto o Superior Completo" \
"Superior=Alto", ["Bajo", "Medio", "Alto"], index=["Bajo", "Medio", "Alto"].index(NivelDeEducacion))


# Función para resetear las entradas
def reset_inputs():
    global Edad, EdadPrimNac, Regiones, NivelDeRiqueza, ViolenciaEmocional, NivelDeEducacion
    Edad = EdadPrimNac = 0
    Regiones = "Lima"
    NivelDeRiqueza = "Medio"
    ViolenciaEmocional = 0
    NivelDeEducacion = "Medio"

# Botón para predecir
if st.sidebar.button("Predecir"):
    # Validar las entradas
    if all(isinstance(val, (int, float)) and val >= 0 for val in [Edad, EdadPrimNac]):
        # Crear un DataFrame con las entradas del usuario
        obs = pd.DataFrame({
            'Edad': [Edad],
            'EdadPrimNac': [EdadPrimNac],
            'Regiones': [Regiones],
            'NivelDeRiqueza': [NivelDeRiqueza],
            'ViolenciaEmocional': [ViolenciaEmocional],
            'NivelDeEducacion': [NivelDeEducacion]
        })

        # Mostrar el DataFrame de entradas para depuración
        st.write("DataFrame de Entradas:")
        st.write(obs)

        #----------------------Pipeline-------------------------
        # Predecir usando el modelo
        target = regressor.predict(obs)
        pred = int(target[0])

        # Mostrar la predicción con un tamaño de fuente grande usando markdown
        if pred == 0:
            st.markdown('<p style="font-size: 40px; color: red;">Accedió a control prenatal: No</p>',unsafe_allow_html=True)
        else:
            st.markdown('<p style="font-size: 40px; color: green;">Accedió a control prenatal: Sí</p>',unsafe_allow_html=True)



    else:
        st.warning("Rellene todos los espacios en blanco")

# Colocar el botón "Resetear" debajo del botón "Predecir"
if st.sidebar.button("Resetear"):
    # Resetear inputs
    reset_inputs()

#   R&D Spend	Administration	Marketing Spend  Ciudad  
#	  142107.34  	91391.77	366168.42         Florida    ---->

# Cambiar los valores.
# Para asignar valores: ver los rangos de las cuantitativas ( MÍNIMO --MÁXIMO)
# eso determinan  cómo predice el modelo. 

#  streamlit run streamlitpipelines.py       en la consola
#  pip freeze > requirements.txt