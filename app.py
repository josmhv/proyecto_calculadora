"""
Aplicacion en Streamlit para el reconocimiento de operaciones matematicas
"""
import streamlit as st
from streamlit_drawable_canvas import st_canvas
import numpy as np

from model_loader import load_model, save_uploaded_model, predict_with_model
from image_processor import prepare_for_model, is_canvas_empty
from calculator import (
    get_operator_symbol,
    build_expression,
    safe_calculate,
    format_result,
    OPERATOR_SYMBOLS
)


# Configuracion de la pagina
st.set_page_config(
    page_title="Calculadora",
    layout="wide"
)

# CSS basico
st.markdown("""
<style>
    .main-title {
        text-align: center;
        color: #1E88E5;
        font-size: 2.5rem;
        margin-bottom: 1rem;
    }
    .result-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 15px;
        text-align: center;
        color: white;
        font-size: 1.5rem;
        margin: 20px 0;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    }
    .prediction-label {
        font-size: 1.2rem;
        font-weight: bold;
        color: #333;
        text-align: center;
    }
    .canvas-container {
        display: flex;
        justify-content: center;
        margin-bottom: 10px;
    }
    .stButton > button {
        width: 100%;
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)

# Titulo
st.markdown('<h1 class="main-title">Proyecto 2 | Reconocimiento de operaciones matemáticas</h1>', unsafe_allow_html=True)
st.markdown("---")


# Inicializacion del estado de los modelos
if 'digit_model' not in st.session_state:
    st.session_state.digit_model = None
    st.session_state.digit_model_type = None
# Para los operadores
if 'operator_model' not in st.session_state:
    st.session_state.operator_model = None
    st.session_state.operator_model_type = None


if 'canvas_keys' not in st.session_state:
    st.session_state.canvas_keys = {
        'num1': 0,
        'num2': 1,
        'operator': 2,
        'exp1': 3,
        'exp2': 4
    }


def clear_canvas(canvas_name: str):
    """Incrementa la clave del lienzo para forzar un redibujo (limpiando el lienzo)."""
    st.session_state.canvas_keys[canvas_name] += 5


# Sidebar
with st.sidebar:
    st.header("Cargar Modelos")
    
    st.subheader("Modelo para los Dígitos")
    st.caption("Para reconocer números (0-9)")
    digit_model_file = st.file_uploader(
        "Subir modelo de dígitos",
        type=['pt', 'pkl', 'joblib'],
        key='digit_upload',
        help="Formatos soportados: .pt (PyTorch), .pkl/.joblib (scikit-learn)"
    )
    
    if digit_model_file is not None:
        try:
            temp_path = save_uploaded_model(digit_model_file)
            model, model_type = load_model(temp_path)
            st.session_state.digit_model = model
            st.session_state.digit_model_type = model_type
            st.success(f"Modelo de dígitos cargado ({model_type})")
        except Exception as e:
            st.error(f"Error al cargar: {str(e)}")
    
    st.markdown("---")
    
    st.subheader("Modelo para los Operadores")
    st.caption("Para reconocer +, -, *, /")
    operator_model_file = st.file_uploader(
        "Subir modelo de operadores",
        type=['pt', 'pkl', 'joblib'],
        key='operator_upload',
        help="Formatos soportados: .pt (PyTorch), .pkl/.joblib (scikit-learn)"
    )
    
    if operator_model_file is not None:
        try:
            temp_path = save_uploaded_model(operator_model_file)
            model, model_type = load_model(temp_path)
            st.session_state.operator_model = model
            st.session_state.operator_model_type = model_type
            st.success(f"Modelo de operador cargado ({model_type})")
        except Exception as e:
            st.error(f"Error al cargar: {str(e)}")
    
    st.markdown("---")
    
    # Estado de los modelos
    st.subheader("Estado de los Modelos")
    col1, col2 = st.columns(2)
    with col1:
        if st.session_state.digit_model is not None:
            st.success("Dígitos ✓")
        else:
            st.warning("Dígitos ✗")
    with col2:
        if st.session_state.operator_model is not None:
            st.success("Operador ✓")
        else:
            st.warning("Operador ✗")


# Configuracion del canvas
CANVAS_SIZE = 200
STROKE_WIDTH = 8
BACKGROUND_COLOR = "#ADD8E6"  
OPERATOR_BACKGROUND_COLOR = "#FFA500"  
EXPONENT_BACKGROUND_COLOR = "#90EE90"  
STROKE_COLOR = "#000000"  


def create_operator_canvas(label: str, canvas_key: str) -> tuple:
    """Crea un lienzo de dibujo para el operador con un fondo naranja."""
    st.markdown(f"**{label}**")
    
    canvas_result = st_canvas(
        fill_color="rgba(0, 0, 0, 0)",
        stroke_width=STROKE_WIDTH,
        stroke_color=STROKE_COLOR,
        background_color=OPERATOR_BACKGROUND_COLOR,
        height=CANVAS_SIZE,
        width=CANVAS_SIZE,
        drawing_mode="freedraw",
        key=f"canvas_{canvas_key}_{st.session_state.canvas_keys[canvas_key]}",
        display_toolbar=False
    )
    
    if st.button(f"🗑️ Limpiar", key=f"clear_{canvas_key}"):
        clear_canvas(canvas_key)
        st.rerun()
    
    return canvas_result


def create_canvas(label: str, canvas_key: str) -> tuple:
    """
    Crea un lienzo de dibujo con un boton de limpiar.
    
    Returns:
        Tuple of (canvas_result, column for displaying prediction)
    """
    st.markdown(f"**{label}**")
    
    canvas_result = st_canvas(
        fill_color="rgba(0, 0, 0, 0)",
        stroke_width=STROKE_WIDTH,
        stroke_color=STROKE_COLOR,
        background_color=BACKGROUND_COLOR,
        height=CANVAS_SIZE,
        width=CANVAS_SIZE,
        drawing_mode="freedraw",
        key=f"canvas_{canvas_key}_{st.session_state.canvas_keys[canvas_key]}",
        display_toolbar=False
    )
    
    if st.button(f"🗑️ Limpiar", key=f"clear_{canvas_key}"):
        clear_canvas(canvas_key)
        st.rerun()
    
    return canvas_result



st.subheader("Dibuja la Operación Matemática")

# Canvas para exponentes
EXPONENT_CANVAS_SIZE = 100


def create_exponent_canvas(label: str, canvas_key: str) -> tuple:
    """Crea un lienzo para exponentes."""
    st.markdown(f"<small>{label}</small>", unsafe_allow_html=True)
    
    canvas_result = st_canvas(
        fill_color="rgba(0, 0, 0, 0)",
        stroke_width=5,
        stroke_color=STROKE_COLOR,
        background_color=EXPONENT_BACKGROUND_COLOR,
        height=EXPONENT_CANVAS_SIZE,
        width=EXPONENT_CANVAS_SIZE,
        drawing_mode="freedraw",
        key=f"canvas_{canvas_key}_{st.session_state.canvas_keys[canvas_key]}",
        display_toolbar=False
    )
    
    if st.button(f"🗑️", key=f"clear_{canvas_key}"):
        clear_canvas(canvas_key)
        st.rerun()
    
    return canvas_result


# columnas para Num1^Exp1, Operador, Num2^Exp2
col1, col2, col3 = st.columns([1, 1, 1])

with col1:
    st.markdown("### Primer Término")
    # Exponente 1
    exp_col, _ = st.columns([1, 1])
    with exp_col:
        st.markdown("")  
    _, exp_col2 = st.columns([1, 1])
    with exp_col2:
        canvas_exp1 = create_exponent_canvas("Exponente", "exp1")
    
    # Numero base 1
    canvas_num1 = create_canvas("Dígito Base", "num1")

with col2:
    st.markdown("### Operador")
    st.markdown('<div style="height: 200px;"></div>', unsafe_allow_html=True)
    canvas_op = create_operator_canvas("(+, -, *, /)", "operator")

with col3:
    st.markdown("### Segundo Término")
    # Exponente 2
    exp_col3, _ = st.columns([1, 1])
    with exp_col3:
        st.markdown("")  
    _, exp_col4 = st.columns([1, 1])
    with exp_col4:
        canvas_exp2 = create_exponent_canvas("Exponente", "exp2")
    
    # Numero base 2
    canvas_num2 = create_canvas("Dígito Base", "num2")

st.markdown("---")


# Funcion de prediccion
def get_digit_prediction(canvas_result) -> tuple:
    """Obtiene la prediccion para un lienzo de dígito."""
    if is_canvas_empty(canvas_result):
        return None, "Vacío"
    
    if st.session_state.digit_model is None:
        return None, "Sin modelo"
    
    try:
        processed = prepare_for_model(canvas_result)
        if processed is None:
            return None, "Error"
        
        prediction = predict_with_model(
            st.session_state.digit_model,
            st.session_state.digit_model_type,
            processed
        )
        return prediction, str(prediction)
    except Exception as e:
        return None, f"Error: {str(e)[:20]}"


def get_operator_prediction(canvas_result) -> tuple:
    """Obtiene la prediccion para el lienzo del operador."""
    if is_canvas_empty(canvas_result):
        return None, "Vacío"
    
    if st.session_state.operator_model is None:
        return None, "Sin modelo"
    
    try:
        processed = prepare_for_model(canvas_result)
        if processed is None:
            return None, "Error"
        
        prediction = predict_with_model(
            st.session_state.operator_model,
            st.session_state.operator_model_type,
            processed
        )
        operator = get_operator_symbol(prediction)
        return prediction, operator
    except Exception as e:
        return None, f"Error: {str(e)[:20]}"


# Boton de calcular
st.markdown("---")
if st.button("Calcular Resultado", type="primary", use_container_width=True):
    # Obtencion de las predicciones
    pred_num1, label_num1 = get_digit_prediction(canvas_num1)
    pred_num2, label_num2 = get_digit_prediction(canvas_num2)
    pred_op, label_op = get_operator_prediction(canvas_op)
    pred_exp1, label_exp1 = get_digit_prediction(canvas_exp1)
    pred_exp2, label_exp2 = get_digit_prediction(canvas_exp2)
    
    # Mostrar predicciones
    st.subheader("Predicciones")
    cols = st.columns(5)
    
    with cols[0]:
        st.metric("Número 1", label_num1)
    with cols[1]:
        st.metric("Operador", label_op)
    with cols[2]:
        st.metric("Número 2", label_num2)
    with cols[3]:
        st.metric("Exp. 1", label_exp1)
    with cols[4]:
        st.metric("Exp. 2", label_exp2)
    
    # Calcular si tenemos TODAS las predicciones validas
    if all([pred_num1 is not None, pred_num2 is not None, 
            pred_op is not None, pred_exp1 is not None, pred_exp2 is not None]):
        operator = get_operator_symbol(pred_op)
        
        # Aqui construimos las expresiones
        expression = build_expression(
            pred_num1,
            pred_num2,
            operator,
            pred_exp1,
            pred_exp2
        )
        
        # Calculamos el resultado
        result, success = safe_calculate(
            pred_num1,
            pred_num2,
            operator,
            pred_exp1,
            pred_exp2
        )
        
        # Mostramos el resultado
        st.markdown("---")
        st.subheader("Resultado")
        
        if success:
            formatted_result = format_result(result)
            st.markdown(
                f'<div class="result-box">{expression} = <b>{formatted_result}</b></div>',
                unsafe_allow_html=True
            )
        else:
            st.error(f"{result}")
    else:
        st.warning("Por favor, dibuja todos los elementos (números, exponentes y operador) y carga los modelos.")


# Seccion informativa
with st.expander("Instrucciones de Uso"):
    st.markdown("""
    ### Cómo usar esta aplicación:
    
    1. **Carga los modelos** en la barra lateral:
       - Un modelo para dígitos (0-9)
       - Un modelo para operadores (+, -, *, x, /)
    
    2. **Dibuja los elementos** en los canvases:
       - **Exponentes**: Arriba de cada número (como en notación matemática)
       - **Números base**: Los dígitos de la operación
       - **Operador**: El símbolo de la operación (+, -, *, x, /)
    
    3. **Presiona "Calcular"** para ver el resultado
    
    ### Formatos de modelo soportados:
    - **PyTorch**: Archivos `.pt`
    - **scikit-learn**: Archivos `.pkl` o `.joblib`
    
    ### Especificaciones:
    - Tamaño de entrada: **100x100 píxeles**
    - El modelo de dígitos debe predecir clases **0-9**
    - El modelo de operadores debe predecir clases **0-4** (0=+, 1=-, 2=*, 3=x, 4=/)
    """)

