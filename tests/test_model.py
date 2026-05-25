import pytest
import numpy as np
import onnxruntime as ort
import os
# Importamos la función de descarga
from onnx_mlops_U2.app.model_loader import download_model

# Ejecutamos la descarga antes de los tests
@pytest.fixture(scope="session", autouse=True)
def setup_model():
    if not os.path.exists("model.onnx"):
        download_model()

def test_model_inference():
    session = ort.InferenceSession("model.onnx")
    input_name = session.get_inputs()[0].name
    # Usamos las dimensiones correctas para MobileNetV3 (1, 3, 224, 224)
    dummy_input = np.random.randn(1, 3, 224, 224).astype(np.float32)
    
    output = session.run(None, {input_name: dummy_input})
    assert len(output) > 0