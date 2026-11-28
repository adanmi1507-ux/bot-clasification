
import numpy as np
from PIL import Image, ImageOps
from tf_keras.models import load_model

# Cargar modelo y etiquetas una sola vez al importar el archivo
model = load_model("keras_model.h5", compile=False)

with open("labels.txt", "r", encoding="utf-8") as f:
    # Las etiquetas vienen como "0 NombreClase"; se quita el número
    labels = [line.strip().split(" ", 1)[-1] for line in f if line.strip()]


def detect_bird(image):
    """
    Recibe una imagen PIL (o la ruta a una imagen).
    Devuelve (nombre_de_clase, confianza).
    """
    if isinstance(image, str):
        image = Image.open(image)

    # Redimensionar y recortar al centro a 224x224
    image = ImageOps.fit(image.convert("RGB"), (224, 224), Image.Resampling.LANCZOS)

    # Normalizar a [-1, 1] y darle forma (1, 224, 224, 3)
    arr = (np.asarray(image).astype(np.float32) / 127.5) - 1
    data = np.expand_dims(arr, axis=0)

    # Predecir
    prediction = model.predict(data, verbose=0)[0]
    index = int(np.argmax(prediction))

    return labels[index], float(prediction[index])

from PIL import Image
import matplotlib.pyplot as plt
from bird_utils import detect_bird

image = Image.open("mi_imagen.jpg")

clase, confianza = detect_bird(image)
print("Clase:", clase)
print("Confianza:", confianza)

plt.imshow(image)
plt.title(f"Predicción: {clase} ({confianza*100:.2f}%)")
plt.axis("off")
plt.show()