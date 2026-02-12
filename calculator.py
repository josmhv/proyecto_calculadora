"""
Modulo de calculadora
Maneja las operaciones matematicas basadas en los digitos y operadores predichos.
"""
from typing import Union, Tuple, Optional


# Mapeo del operador al simbolo
OPERATOR_MAP = {
    0: '+',
    1: '-',
    2: '*',
    3: '/'
}

OPERATOR_SYMBOLS = ['+', '-', '*', '/']


def get_operator_symbol(prediction: int) -> str:
    """
    Convierte el indice de prediccion del operador a un simbolo.
    
    Args:
        prediction: Indice de clase predicho (0-3)
        
    Returns:
        Simbolo del operador (+, -, *, /)
    """
    return OPERATOR_MAP.get(prediction, '+')


def build_expression(
    num1: int,
    num2: int,
    operator: str,
    exp1: Optional[int] = None,
    exp2: Optional[int] = None
) -> str:
    """
    Construye una expresion matematica a partir de los componentes.
    
    Args:
        num1: Primer numero
        num2: Segundo numero
        operator: Simbolo del operador (+, -, *, /)
        exp1: Exponente del primer numero (opcional)
        exp2: Exponente del segundo numero (opcional)
        
    Returns:
        Representacion de la expresion
    """
    # Construccion del primer termino
    if exp1 is not None and exp1 != 0 and exp1 != 1:
        term1 = f"({num1}^{exp1})"
    elif exp1 == 0:
        term1 = "1" 
    else:
        term1 = str(num1)
    
    # Construccion del segundo termino
    if exp2 is not None and exp2 != 0 and exp2 != 1:
        term2 = f"({num2}^{exp2})"
    elif exp2 == 0:
        term2 = "1" 
    else:
        term2 = str(num2)
    
    return f"{term1} {operator} {term2}"


def safe_calculate(
    num1: int,
    num2: int,
    operator: str,
    exp1: Optional[int] = None,
    exp2: Optional[int] = None
) -> Tuple[Union[float, str], bool]:
    """
    Realiza una operacion matematica de manera segura.
    
    Args:
        num1: Primer numero
        num2: Segundo numero
        operator: Simbolo del operador (+, -, *, /)
        exp1: Exponente del primer numero (opcional)
        exp2: Exponente del segundo numero (opcional)
        
    Returns:
        Tuple of (resultado o mensaje de error, booleano de exito)
    """
    try:
        # Aplicacion de los exponentes
        if exp1 is not None:
            value1 = num1 ** exp1
        else:
            value1 = num1
        
        if exp2 is not None:
            value2 = num2 ** exp2
        else:
            value2 = num2
        
        # Realizacion de la operacion
        if operator == '+':
            result = value1 + value2
        elif operator == '-':
            result = value1 - value2
        elif operator == '*':
            result = value1 * value2
        elif operator == '/':
            if value2 == 0:
                return "Error: División por cero", False
            result = value1 / value2
        else:
            return f"Error: Operador desconocido '{operator}'", False
        
        # Formateo del resultado
        if isinstance(result, float) and result == int(result):
            result = int(result)
        
        return result, True
        
    except OverflowError:
        return "Error: Resultado demasiado grande", False
    except Exception as e:
        return f"Error: {str(e)}", False


def format_result(result: Union[float, int], max_decimals: int = 4) -> str:
    """
    Formatea el resultado para mostrarlo.
    
    Args:
        result: Resultado numerico
        max_decimals: Numero maximo de decimales a mostrar
        
    Returns:
        Cadena formateada
    """
    if isinstance(result, float):
        if result == int(result):
            return str(int(result))
        return f"{result:.{max_decimals}f}".rstrip('0').rstrip('.')
    return str(result)
