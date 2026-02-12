"""
Modulo de procesamiento de imagenes
Maneja el preprocesamiento de dibujos en el lienzo para la entrada del modelo.
Tamaño objetivo: 100x100 píxeles
"""
import numpy as np
from PIL import Image
import cv2


# Tamaño objetivo para la entrada del modelo
TARGET_SIZE = (28, 28)


def convert_canvas_to_image(canvas_result) -> np.ndarray:
    """
    Convierte un resultado de streamlit-drawable-canvas a un array numpy.
    
    Args:
        canvas_result: Resultado de st_canvas component
        
    Returns:
        Imagen en formato numpy (RGBA format)
    """
    if canvas_result is None or canvas_result.image_data is None:
        return None
    
    return canvas_result.image_data


def extract_drawing_from_canvas(image_data: np.ndarray) -> np.ndarray:
    """
    Extrae el dibujo (trazos negros) del lienzo con fondo azul claro.
    
    Args:
        image_data: Imagen RGBA del lienzo
        
    Returns:
        Imagen en escala de grises con fondo blanco y trazos negros
    """
    if image_data is None:
        return None
    
    # Conversion RGBA a RGB
    if image_data.shape[2] == 4:
        alpha = image_data[:, :, 3]
        grayscale = np.ones((image_data.shape[0], image_data.shape[1]), dtype=np.uint8) * 255
        grayscale[alpha > 50] = 0
    else:
        grayscale = cv2.cvtColor(image_data, cv2.COLOR_RGB2GRAY)
    
    return grayscale


def resize_image(image: np.ndarray, target_size: tuple = TARGET_SIZE) -> np.ndarray:
    """
    Redimensiona la imagen al tamaño objetivo.
    
    Args:
        image: Imagen en escala de grises de entrada
        target_size: Dimensiones objetivo (ancho, alto)
        
    Returns:
        Resized image
    """
    if image is None:
        return None
    
    return cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)


def normalize_image(image: np.ndarray) -> np.ndarray:
    """
    Normaliza los valores de píxeles de la imagen al rango [0, 1].
    
    Args:
        image: Imagen de entrada con valores de píxeles 0-255
        
    Returns:
        Imagen normalizada con valores 0-1
    """
    if image is None:
        return None
    
    return image.astype(np.float32) / 255.0


def invert_image(image: np.ndarray) -> np.ndarray:
    """
    Invierte los colores de la imagen (útil si el modelo espera blanco sobre negro).
    
    Args:
        image: Imagen en escala de grises de entrada
        
    Returns:
        Imagen invertida
    """
    if image is None:
        return None
    
    if image.max() <= 1.0:
        return 1.0 - image
    return 255 - image


def prepare_for_model(canvas_result, invert: bool = True) -> np.ndarray:
    """
    Pipeline de preprocesamiento completo para dibujos en el lienzo.
    
    Args:
        canvas_result: Resultado de st_canvas component
        invert: Whether to invert image (True for white-on-black output)
        
    Returns:
        Imagen preprocesada lista para la entrada del modelo (100x100, normalizada)
    """
    # Conversion de canvas a un array numpy
    image_data = convert_canvas_to_image(canvas_result)
    if image_data is None:
        return None
    
    # Extrae el dibujo del lienzo
    grayscale = extract_drawing_from_canvas(image_data)
    if grayscale is None:
        return None
    
    # Redimensiona la imagen al tamaño objetivo
    resized = resize_image(grayscale, TARGET_SIZE)
    
    # Normaliza
    normalized = normalize_image(resized)
    
    # Inviertanlo si es necesario!!
    if invert:
        normalized = invert_image(normalized)
    
    return normalized


def is_canvas_empty(canvas_result) -> bool:
    """
    Verifica si el lienzo está vacío (nada dibujado).
    
    Args:
        canvas_result: Resultado de st_canvas component
        
    Returns:
        True si el lienzo está vacío o no tiene dibujo
    """
    if canvas_result is None or canvas_result.image_data is None:
        return True
    
    # Verifica si hay dibujo (valores alpha no cero)
    image_data = canvas_result.image_data
    if image_data.shape[2] == 4:
        alpha = image_data[:, :, 3]
        return np.sum(alpha > 50) < 100
    
    return True
