import os
import shutil

def download_model():
    # En un caso real, aquí usarías boto3 para descargar de S3
    bucket_path = os.getenv("BUCKET_PATH", "./storage")
    model_name = "mobilenetv3_small_075_Opset17.onnx"
    
    source = os.path.join(bucket_path, model_name)
    destination = "./model.onnx"
    
    if os.path.exists(source):
        shutil.copy(source, destination)
        print(f"Modelo descargado correctamente en {destination}")
    else:
        raise FileNotFoundError(f"No se encontró el modelo en {source}")