"""
Módulo de Carga de Modelos
Maneja la carga de modelos PyTorch (.pt) y scikit-learn (.pkl/.joblib).
"""
import os
import tempfile
from typing import Any, Tuple, Optional


def load_pytorch_model(file_path: str) -> Any:
    """
    Carga un modelo PyTorch desde un archivo .pt.
    
    Args:
        file_path: Ruta al archivo .pt del modelo
        
    Returns:
        Modelo PyTorch cargado en modo de evaluación
    """
    import torch
    
    model = torch.load(file_path, map_location=torch.device('cpu'))
    
    # If the loaded object is a state_dict, we can't use it directly
    # In that case, we assume it's already a full model
    if hasattr(model, 'eval'):
        model.eval()
    
    return model


def load_sklearn_model(file_path: str) -> Any:
    """
    Carga un modelo scikit-learn desde un archivo .pkl o .joblib.
    
    Args:
        file_path: Ruta al archivo .pkl o .joblib del modelo
        
    Returns:
        Modelo scikit-learn cargado
    """
    import joblib
    
    # Always use joblib to load (it can handle both .pkl and .joblib)
    return joblib.load(file_path)


def load_model(file_path: str) -> Tuple[Any, str]:
    """
    Detecta automaticamente y carga un modelo basado en la extension del archivo.
    
    Args:
        file_path: Ruta al archivo del modelo
        
    Returns:
        Tupla de (modelo cargado, tipo de modelo)
    """
    extension = os.path.splitext(file_path)[1].lower()
    
    if extension == '.pt':
        return load_pytorch_model(file_path), 'pytorch'
    elif extension in ['.pkl', '.joblib']:
        return load_sklearn_model(file_path), 'sklearn'
    else:
        raise ValueError(f"Unsupported model format: {extension}. Use .pt, .pkl, or .joblib")


def save_uploaded_model(uploaded_file) -> str:
    """
    Guarda un archivo subido a una ubicación temporal.
    
    Args:
        uploaded_file: Objeto UploadedFile de Streamlit
        
    Returns:
        Ruta al archivo temporal guardado
    """
    # Crear un archivo temporal con la extension correcta
    suffix = os.path.splitext(uploaded_file.name)[1]
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        return tmp_file.name


def predict_with_model(model, model_type: str, image_array) -> int:
    """
    Realiza una predicción utilizando el modelo cargado.
    
    Args:
        model: El modelo cargado (PyTorch o sklearn)
        model_type: Tipo de modelo ('pytorch' o 'sklearn')
        image_array: Imagen preprocesada como array numpy
        
    Returns:
        Indice de la clase predicha
    """
    import numpy as np
    
    if model_type == 'pytorch':
        import torch
        
        # Asegúrate de que la imagen esté en el formato correcto para PyTorch
        if len(image_array.shape) == 2:
            # Agrega dimensiones de lote y canal: (H, W) -> (1, 1, H, W)
            image_tensor = torch.FloatTensor(image_array).unsqueeze(0).unsqueeze(0)
        elif len(image_array.shape) == 3:
            # Agrega dimension de lote: (C, H, W) -> (1, C, H, W)
            image_tensor = torch.FloatTensor(image_array).unsqueeze(0)
        else:
            image_tensor = torch.FloatTensor(image_array)
        
        with torch.no_grad():
            output = model(image_tensor)
            prediction = output.argmax(dim=1).item()
        
        return prediction
    
    else:  # sklearn
        # Aplana la imagen para los modelos sklearn
        if len(image_array.shape) > 1:
            image_flat = image_array.flatten().reshape(1, -1)
        else:
            image_flat = image_array.reshape(1, -1)
        
        # Verifica si el modelo es un diccionario con el modelo y el escalador
        if isinstance(model, dict) and 'model' in model:
            actual_model = model['model']
            scaler = model.get('scaler', None)
            
            if scaler is not None:
                image_flat = scaler.transform(image_flat)
            
            prediction = actual_model.predict(image_flat)[0]
        else:
            prediction = model.predict(image_flat)[0]
        
        return int(prediction)
