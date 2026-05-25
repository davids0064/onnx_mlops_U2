from fastapi import FastAPI, HTTPException
import onnxruntime as ort
import numpy as np
import os
from datetime import datetime
from onnx_mlops_U2.app.model_loader import download_model

# Asegurar que el modelo existe al iniciar
download_model()

app = FastAPI()
session = ort.InferenceSession("model.onnx")

def log_prediction(data, prediction):
    # Determinar archivo según ambiente
    env = os.getenv("APP_ENV", "dev")
    filename = f"predicciones_{env}.txt"
    
    with open(filename, "a") as f:
        log_entry = f"{datetime.now()} - Input: {data} - Output: {prediction}\n"
        f.write(log_entry)

@app.post("/predict")
async def predict(data: list):
    try:
        # Transformar lista a formato de entrada del modelo (ejemplo 1x3x224x224)
        input_data = np.array(data, dtype=np.float32)
        input_name = session.get_inputs()[0].name
        
        result = session.run(None, {input_name: input_data})
        prediction = result[0].tolist()
        
        # Loggear predicción
        log_prediction(data, prediction)
        
        return {"prediction": prediction}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))