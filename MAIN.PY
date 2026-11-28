# ==================================================================
# PARTE 1: CÓDIGO BASE (Teachable Machine)
# ==================================================================
import tf_keras as keras  # TensorFlow is required for Keras to work
from PIL import Image, ImageOps  # Install pillow instead of PIL
import numpy as np
from tf_keras.models import load_model

# Disable scientific notation for clarity
np.set_printoptions(suppress=True)

# Load the model
model = load_model("keras_model.h5", compile=False)

# Load the labels
class_names = open("labels.txt", "r").readlines()

# Create the array of the right shape to feed into the keras model
data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)

# Replace this with the path to your image
image = Image.open("mi_imagen.jpg")   # <- se agregó esta línea (faltaba en el original)
image = image.convert("RGB")

# resizing the image to be at least 224x224 and then cropping from the center
size = (224, 224)
image = ImageOps.fit(image, size, Image.Resampling.LANCZOS)

# turn the image into a numpy array
image_array = np.asarray(image)

# Normalize the image
normalized_image_array = (image_array.astype(np.float32) / 127.5) - 1

# Load the image into the array
data[0] = normalized_image_array

# Predicts the model
prediction = model.predict(data)
index = np.argmax(prediction)
class_name = class_names[index]
confidence_score = prediction[0][index]

# Print prediction and confidence score
print("Class:", class_name[2:], end="")
print("Confidence Score:", confidence_score)


# ==================================================================
# PARTE 2: FUNCIONES EXTRA
# ==================================================================
import os
import csv
import math
import matplotlib.pyplot as plt

# Etiquetas limpias (sin el número del inicio ni saltos de línea)
labels = [l.strip().split(" ", 1)[-1] for l in class_names if l.strip()]


def preprocess(img):
    """Convierte una imagen PIL (o ruta) en un array (1, 224, 224, 3) normalizado."""
    if isinstance(img, str):
        img = Image.open(img)
    img = ImageOps.fit(img.convert("RGB"), (224, 224), Image.Resampling.LANCZOS)
    arr = (np.asarray(img).astype(np.float32) / 127.5) - 1
    return np.expand_dims(arr, axis=0)


def detect_bird(img):
    """Devuelve (clase, confianza) de la mejor predicción."""
    pred = model.predict(preprocess(img), verbose=0)[0]
    i = int(np.argmax(pred))
    return labels[i], float(pred[i])


def detect_bird_top_k(img, k=3):
    """Devuelve lista de (clase, confianza) con las k mejores predicciones."""
    pred = model.predict(preprocess(img), verbose=0)[0]
    top = np.argsort(pred)[::-1][:k]
    return [(labels[i], float(pred[i])) for i in top]


def show_image_with_prediction(img, nombre, confianza):
    """Muestra la imagen con su predicción y confianza."""
    if isinstance(img, str):
        img = Image.open(img)
    plt.figure(figsize=(6, 6))
    plt.imshow(img)
    plt.title(f"Predicción: {nombre} ({confianza*100:.2f}%)", fontsize=14, color="blue")
    plt.axis("off")
    plt.show()


def classify_folder(folder, k=3):
    """Clasifica todas las imágenes de una carpeta."""
    extensiones = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    resultados = []
    for archivo in sorted(os.listdir(folder)):
        if not archivo.lower().endswith(extensiones):
            continue
        try:
            resultados.append({"archivo": archivo,
                               "prediccion": detect_bird_top_k(os.path.join(folder, archivo), k=k)})
        except Exception as e:
            print(f"No se pudo procesar {archivo}: {e}")
    return resultados


def show_folder_results(folder, resultados, columnas=4):
    """Muestra una cuadrícula con las imágenes y su predicción principal."""
    n = len(resultados)
    if n == 0:
        print("No se encontraron imágenes.")
        return
    filas = math.ceil(n / columnas)
    plt.figure(figsize=(4 * columnas, 4 * filas))
    for i, r in enumerate(resultados):
        img = Image.open(os.path.join(folder, r["archivo"]))
        nombre, conf = r["prediccion"][0]
        plt.subplot(filas, columnas, i + 1)
        plt.imshow(img)
        plt.title(f"{nombre}\n{conf*100:.1f}%", fontsize=10)
        plt.axis("off")
    plt.tight_layout()
    plt.show()


def save_results_csv(resultados, salida="resultados.csv"):
    """Guarda la mejor predicción de cada imagen en un CSV."""
    with open(salida, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["archivo", "clase", "confianza"])
        for r in resultados:
            nombre, conf = r["prediccion"][0]
            writer.writerow([r["archivo"], nombre, f"{conf:.4f}"])
    print(f"Resultados guardados en {salida}")


# ==================================================================
# PARTE 3: USO DE LAS FUNCIONES
# ==================================================================
original = Image.open("mi_imagen.jpg")

nombre, conf = detect_bird(original)
print("\nClase:", nombre)
print("Confianza:", conf)

print("\nTop 3:")
for n, c in detect_bird_top_k(original, k=3):
    print(f"  {n}: {c*100:.2f}%")

show_image_with_prediction(original, nombre, conf)

# Para clasificar una carpeta completa, descomenta:
# carpeta = "mis_imagenes"
# resultados = classify_folder(carpeta, k=3)
# show_folder_results(carpeta, resultados)
# save_results_csv(resultados)