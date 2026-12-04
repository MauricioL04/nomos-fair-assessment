"""Vista de código para evaluación humana/LLM; nunca para ejecutar las pruebas."""

import ast
import io
import re
import tokenize

from nomos.debias.detect import tapar_conocidos, tapar_dni_suelto


def codigo_para_asistente(code: str, conocidos: list[str]) -> str:
    """A3 necesita ver también código incompleto para poder ayudar a corregirlo."""
    try:
        ast.parse(code)
    except (SyntaxError, ValueError):
        lineas = code.splitlines(keepends=True)
        # La indentación inválida no debe impedir encontrar comentarios posteriores.
        sin_sangria = [l.lstrip(" \t\f") for l in lineas]
        try:
            for token in tokenize.generate_tokens(io.StringIO("".join(sin_sangria)).readline):
                if token.type == tokenize.COMMENT:
                    fila, columna = token.start
                    linea = lineas[fila - 1]
                    sangria = len(linea) - len(sin_sangria[fila - 1])
                    lineas[fila - 1] = linea[:columna + sangria] + linea[token.end[1] + sangria:]
        except (tokenize.TokenError, IndentationError, SyntaxError):
            pass  # conservar lo escrito y los comentarios ya identificados
        return tapar_conocidos("".join(lineas), conocidos)
    return codigo_para_juez(code, conocidos)


def codigo_para_juez(code: str, conocidos: list[str]) -> str:
    try:
        tree = ast.parse(code)
        docs = {n.value.lineno for n in ast.walk(tree)
                if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)
                and isinstance(n.value.value, str)}
        tokens = []
        for token in tokenize.generate_tokens(io.StringIO(code).readline):
            value = token.string
            if token.type == tokenize.COMMENT:
                value = ""
            elif token.type == tokenize.NAME:
                value = tapar_conocidos(value, conocidos)
            elif token.type == tokenize.STRING:
                literal = ast.literal_eval(value)
                if token.start[0] in docs:
                    value = '""'
                elif isinstance(literal, str):
                    value = repr(tapar_conocidos(literal, conocidos))
                else:
                    value = tapar_conocidos(value, conocidos)
            elif token.type == tokenize.FSTRING_MIDDLE:
                value = re.sub(
                    r"\\(?:u[0-9a-fA-F]{4}|U[0-9a-fA-F]{8}|x[0-9a-fA-F]{2})",
                    lambda m: ast.literal_eval('"' + m.group() + '"'), value,
                )
                value = tapar_conocidos(value, conocidos)
            tokens.append(token._replace(string=value))
        return "\n".join(line.rstrip() for line in tokenize.untokenize(tokens).splitlines())
    except (SyntaxError, ValueError, tokenize.TokenError, IndentationError):
        # Código incompleto: no enviar texto que no se pudo inspeccionar.
        return "[Código no analizable: omitido de la vista del evaluador]"


def limpiar_eventos(value, conocidos: list[str], *, dni_suelto: bool = False):
    """`dni_suelto` tapa además los DNI sin prefijo: solo para el evaluador (no cambia al juez)."""
    if isinstance(value, str):
        texto = tapar_conocidos(value, conocidos)
        return tapar_dni_suelto(texto) if dni_suelto else texto
    if isinstance(value, dict):
        return {k: limpiar_eventos(v, conocidos, dni_suelto=dni_suelto) for k, v in value.items()}
    if isinstance(value, list):
        return [limpiar_eventos(v, conocidos, dni_suelto=dni_suelto) for v in value]
    return value
