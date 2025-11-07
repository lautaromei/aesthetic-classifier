"""
Módulo para evaluar la calidad técnica de imágenes.
Analiza métricas como nitidez, brillo, ruido y balance de color.
"""

import cv2
import numpy as np
from PIL import Image


def normalize_value(value, min_val, max_val, invert=False):
    """Normaliza un valor al rango 0-100 con clipping."""
    norm = (value - min_val) / (max_val - min_val)
    norm = np.clip(norm, 0, 1)
    if invert:
        norm = 1 - norm
    return norm * 100


def pil_to_cv2(pil_image):
    """Convierte una imagen PIL (RGB) a formato OpenCV (BGR numpy array)."""
    # Convertir PIL Image a numpy array (RGB)
    numpy_image = np.array(pil_image)

    # Si es RGB, convertir a BGR para OpenCV
    if len(numpy_image.shape) == 3 and numpy_image.shape[2] == 3:
        opencv_image = cv2.cvtColor(numpy_image, cv2.COLOR_RGB2BGR)
    else:
        opencv_image = numpy_image

    return opencv_image


def evaluate_image_quality(pil_image):
    """
    Evalúa la calidad técnica de una imagen PIL.

    Args:
        pil_image: Imagen en formato PIL.Image

    Returns:
        dict: Diccionario con los scores individuales y el score final.
              Incluye la key 'technical_score' con el valor final.
    """
    # Convertir PIL Image a formato OpenCV
    img = pil_to_cv2(pil_image)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Métricas básicas
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    sharpness = lap.var()
    brightness = np.mean(gray)
    noise_level = np.std(lap)

    b_mean = np.mean(img[:, :, 0])
    g_mean = np.mean(img[:, :, 1])
    r_mean = np.mean(img[:, :, 2])
    color_spread = max(abs(r_mean - g_mean), abs(r_mean - b_mean), abs(g_mean - b_mean))

    # Normalizaciones (ajustadas para fotografía de propiedades)
    sharpness_score = normalize_value(sharpness, 10, 300)                # ajustado: rango ampliado para texturas
    brightness_score = normalize_value(brightness, 80, 200)              # ajustado: evitar imágenes muy oscuras
    noise_score = normalize_value(noise_level, 3, 25, invert=True)       # ajustado: mínimo profesional más alto
    color_score = normalize_value(color_spread, 5, 50, invert=True)      # ajustado: rango más amplio

    # Ponderación (puedes ajustar)
    final_score = (sharpness_score * 0.35 +
                   brightness_score * 0.20 +
                   noise_score * 0.25 +
                   color_score * 0.20)

    return {
        "sharpness_score": round(sharpness_score, 2),
        "brightness_score": round(brightness_score, 2),
        "noise_score": round(noise_score, 2),
        "color_balance_score": round(color_score, 2),
        "technical_score": round(final_score, 2),
        "raw_values": {
            "sharpness": round(sharpness, 2),
            "brightness": round(brightness, 2),
            "noise_level": round(noise_level, 2),
            "color_spread": round(color_spread, 2)
        }
    }
