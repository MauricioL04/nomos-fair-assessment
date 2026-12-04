"""Parte determinista de la rúbrica de calidad de S1 (sección 2.6: legibilidad y mantenibilidad).

Solo `ast` de la biblioteca estándar: el código del candidato se analiza, nunca se ejecuta aquí.
Cada métrica es observable y se reporta tal cual en el desglose de S1; el puntaje en [0, 1]
resta penalizaciones acotadas por categoría, para que un solo problema repetido no hunda la nota.

Umbrales y penalizaciones PROVISIONALES: los fija la rúbrica validada por expertos.
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass

MAX_LINEAS_FUNCION = 40
MAX_COMPLEJIDAD = 10
MAX_ANIDAMIENTO = 4

# categoría → (penalización por ocurrencia, tope de la categoría)
PENALIZACIONES = {
    "excepts_silenciosos": (0.2, 0.4),
    "prints": (0.05, 0.15),
    "funciones_largas": (0.1, 0.2),
    "complejidad_excedida": (0.1, 0.2),
    "anidamiento_excedido": (0.1, 0.1),
    "nombres_de_una_letra": (0.05, 0.15),
    "codigo_inalcanzable": (0.1, 0.2),
}

# Nombres cortos aceptados por convención (índices, descartes, excepciones).
_NOMBRES_CORTOS_OK = {"_", "i", "j", "k", "e"}
_RAMAS = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.IfExp, ast.ExceptHandler, ast.comprehension)
_BLOQUES = (ast.If, ast.For, ast.While, ast.Try, ast.With, ast.AsyncFor, ast.AsyncWith)
_TERMINALES = (ast.Return, ast.Raise, ast.Continue, ast.Break)


@dataclass
class MetricasCalidad:
    parseable: bool
    funciones: int = 0
    max_lineas_funcion: int = 0
    max_complejidad: int = 0
    max_anidamiento: int = 0
    excepts_silenciosos: int = 0  # `except:` desnudo o `except Exception: pass`
    prints: int = 0
    funciones_largas: int = 0
    complejidad_excedida: int = 0
    anidamiento_excedido: int = 0
    nombres_de_una_letra: int = 0  # nombres distintos asignados fuera de bucles y comprensiones
    codigo_inalcanzable: int = 0  # sentencias después de return/raise/continue/break

    def to_dict(self) -> dict:
        return asdict(self)


def _complejidad(func: ast.AST) -> int:
    """Complejidad ciclomática aproximada: 1 + ramas + operandos booleanos extra."""
    total = 1
    for node in ast.walk(func):
        if isinstance(node, _RAMAS):
            total += 1
        elif isinstance(node, ast.BoolOp):
            total += len(node.values) - 1
    return total


def _anidamiento(node: ast.AST, nivel: int = 0) -> int:
    maximo = nivel
    elif_ = node.orelse[0] if isinstance(node, ast.If) and len(node.orelse) == 1 else None
    for hijo in ast.iter_child_nodes(node):
        # Un `elif` queda al mismo nivel que su `if`, no un nivel más adentro.
        es_elif = hijo is elif_ and isinstance(hijo, ast.If)
        siguiente = nivel + 1 if isinstance(hijo, _BLOQUES) and not es_elif else nivel
        maximo = max(maximo, _anidamiento(hijo, siguiente))
    return maximo


def _except_silencioso(handler: ast.ExceptHandler) -> bool:
    if handler.type is None:
        return True
    atrapa_todo = isinstance(handler.type, ast.Name) and handler.type.id in {"Exception", "BaseException"}
    solo_pass = all(isinstance(s, ast.Pass) for s in handler.body)
    return atrapa_todo and solo_pass


def _nombres_de_bucle(tree: ast.AST) -> set[int]:
    """ids de los nodos Name que son destino de un for o de una comprensión."""
    ids = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.For | ast.AsyncFor | ast.comprehension):
            ids.update(id(n) for n in ast.walk(node.target) if isinstance(n, ast.Name))
    return ids


def _inalcanzables(tree: ast.AST) -> int:
    total = 0
    for node in ast.walk(tree):
        for campo in ("body", "orelse", "finalbody"):
            bloque = getattr(node, campo, None)
            if not isinstance(bloque, list):
                continue
            for i, sentencia in enumerate(bloque[:-1]):
                if isinstance(sentencia, _TERMINALES):
                    total += len(bloque) - i - 1
                    break
    return total


def analizar(code: str) -> MetricasCalidad:
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return MetricasCalidad(parseable=False)

    m = MetricasCalidad(parseable=True)
    funciones = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)]
    m.funciones = len(funciones)
    for func in funciones:
        lineas = (func.end_lineno or func.lineno) - func.lineno + 1
        complejidad = _complejidad(func)
        m.max_lineas_funcion = max(m.max_lineas_funcion, lineas)
        m.max_complejidad = max(m.max_complejidad, complejidad)
        m.funciones_largas += lineas > MAX_LINEAS_FUNCION
        m.complejidad_excedida += complejidad > MAX_COMPLEJIDAD

    m.max_anidamiento = _anidamiento(tree)
    m.anidamiento_excedido = int(m.max_anidamiento > MAX_ANIDAMIENTO)
    de_bucle = _nombres_de_bucle(tree)
    cortos: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and _except_silencioso(node):
            m.excepts_silenciosos += 1
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "print":
            m.prints += 1
        elif (
            isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and len(node.id) == 1
            and node.id not in _NOMBRES_CORTOS_OK and id(node) not in de_bucle
        ):
            cortos.add(node.id)
    m.nombres_de_una_letra = len(cortos)
    m.codigo_inalcanzable = _inalcanzables(tree)
    return m


def puntaje(m: MetricasCalidad) -> float:
    """1 menos las penalizaciones acotadas; 0 si el código no se puede parsear."""
    if not m.parseable:
        return 0.0
    resta = sum(min(getattr(m, cat) * pena, tope) for cat, (pena, tope) in PENALIZACIONES.items())
    return max(0.0, round(1.0 - resta, 4))
