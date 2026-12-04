"""Herramientas de RUTA con contrato estricto (Misiones 06 y 07).

El modelo nunca ejecuta nada: el grafo valida los argumentos con Pydantic (extra="forbid") y decide.
"""
import ast
import operator
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

LUGARES = ("Termales La Esmeralda", "Tour Hacienda El Guadual", "Caminata Valle de las Palmas")
MESES = "enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre"


class ArgsCalculo(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expresion: str = Field(..., min_length=1, max_length=80)


class ArgsReserva(BaseModel):
    model_config = ConfigDict(extra="forbid")
    lugar: Literal[LUGARES]
    fecha: str = Field(..., pattern=rf"^([1-9]|[12]\d|3[01]) de ({MESES})$")
    personas: int = Field(..., ge=1, le=20)


SENSIBLES = {"solicitar_reserva"}
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}


def _ev(n):
    if isinstance(n, ast.Expression):
        return _ev(n.body)
    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
        return n.value
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
        v = _ev(n.operand)
        return v if isinstance(n.op, ast.UAdd) else -v
    if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
        a, b = _ev(n.left), _ev(n.right)
        if isinstance(n.op, ast.Pow) and (abs(b) > 10 or abs(a) > 1e6):
            raise ValueError("potencia demasiado grande")
        return _OPS[type(n.op)](a, b)
    raise ValueError("expresión no permitida")


def miles(v):
    """Formato colombiano: punto como separador de miles y coma decimal."""
    if float(v).is_integer():
        return f"{int(v):,}".replace(",", ".")
    return f"{v:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def calcular(expresion: str) -> str:
    """Aritmética segura: recorre el árbol sintáctico con una lista blanca de nodos (sin eval)."""
    expr = ArgsCalculo(expresion=expresion).expresion.replace("×", "*").replace("÷", "/").replace(" ", "")
    return miles(_ev(ast.parse(expr, mode="eval")))


def solicitar_reserva(lugar: str, fecha: str, personas: int) -> str:
    """ACCIÓN SENSIBLE: solo crea una solicitud en borrador; no confirma ni cobra. Requiere aprobación humana."""
    a = ArgsReserva(lugar=lugar, fecha=fecha, personas=personas)
    return f"SOLICITUD DE RESERVA (borrador, sin confirmar ni pagar) → {a.lugar} · {a.fecha} · {a.personas} persona{'s' if a.personas > 1 else ''}"
