import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Configurar el título y la descripción de la app
st.set_page_config(page_title="Predicción de Consumo MPG", layout="centered")
st.title("🚗 Predicción de Consumo de Combustible (MPG)")
st.write("Esta aplicación predice las millas por galón (MPG) de un vehículo utilizando un modelo de Red Neuronal Artificial (MLPRegressor) previamente entrenado.")

# Cargar el pipeline completo de manera segura
@st.cache_resource
def load_model():
    return joblib.load('modelo_red_neuronal_mpg.joblib')

try:
    model = load_model()
    st.success("¡Modelo cargado correctamente!")
except Exception as e:
    st.error(f"Error al cargar el modelo: {e}")
    st.stop()

# Crear la interfaz de entrada de datos
st.header("Características del Vehículo")

# 1. Variable 'cylinders'
cylinders = st.selectbox("Número de Cilindros", options=[3, 4, 5, 6, 8], index=1)

# 2. Variable 'weight'
weight = st.slider("Peso del Vehículo (lbs)", min_value=1500, max_value=5000, value=3000, step=10)

# 3. Variable 'acceleration'
acceleration = st.slider("Aceleración (0 a 60 mph en segundos)", min_value=8.0, max_value=25.0, value=15.0, step=0.1)

# 4. Variable 'model_year'
model_year = st.slider("Año del Modelo (70 para 1970 - 82 para 1982)", min_value=70, max_value=82, value=76, step=1)

# 5. Variable 'origin'
origin = st.selectbox("Origen del Vehículo", options=['usa', 'japan', 'europe'], index=0)

# Botón para calcular la predicción
if st.button("Predecir MPG"):
    # Crear DataFrame con el mismo formato que espera el pipeline
    input_data = pd.DataFrame({
        'cylinders': [cylinders],
        'weight': [weight],
        'acceleration': [acceleration],
        'model_year': [model_year],
        'origin': [origin]
    })
    
    # Realizar predicción utilizando el pipeline completo
    try:
        prediction = model.predict(input_data)[0]
        st.markdown(f"### **El consumo estimado es: {prediction:.2f} MPG**")
        
        # Información complementaria en base al resultado
        if prediction < 18:
            st.warning("⚠️ El consumo de combustible es relativamente alto (baja eficiencia).")
        elif prediction < 30:
            st.info("ℹ️ El consumo de combustible está dentro del rango promedio.")
        else:
            st.success("✅ ¡Excelente eficiencia de combustible!")
    except Exception as e:
        st.error(f"Error al realizar la predicción: {e}")

# Código para lanzar streamlit y exponerlo con localtunnel desde Colab
import os
if not os.path.exists('run_tunnel.sh'):
    with open('run_tunnel.sh', 'w') as f:
        f.write("""
        npm install -g localtunnel
        streamlit run app.py & lt --port 8501
        """)

print("Para ejecutar la app web interactiva, ejecuta la siguiente celda con el comando:")
print("!bash run_tunnel.sh")
