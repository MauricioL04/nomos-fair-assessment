"""Paso 1 del GraphRAG de A4: análisis AST del código final del candidato (sin ejecutarlo).

Cada detector busca, en el árbol sintáctico, la forma en que se manifiesta un PatronFalloIA del
grafo (columna `como_se_manifiesta`) y devuelve evidencia con la línea exacta:

- `cae=True`: el código muestra el patrón de fallo (evidencia de que cayó en la trampa);
- `cae=False`: el código muestra la forma correcta (para verificar autoría y comprensión).

Los detectores son heurísticas deterministas y explicables, no un veredicto: A4 los usa para
**elegir qué preguntar**, nunca para puntuar. Un código que no se puede parsear no produce
evidencia (la entrevista sigue con el guion por defecto).
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterator
from dataclasses import dataclass


@dataclass(frozen=True)
class Evidencia:
    patron: str  # id del PatronFalloIA
    cae: bool
    linea: int
    fragmento: str  # código de esa línea, recortado, para citarlo en la pregunta
    detalle: str


def _fragmento(code: str, node: ast.AST) -> str:
    """La línea completa donde empieza el nodo: es lo que se le cita al candidato."""
    lines = code.splitlines()
    lineno = getattr(node, "lineno", 1)
    line = lines[lineno - 1].strip() if 0 < lineno <= len(lines) else ""
    return line if len(line) <= 80 else line[:77] + "..."


def _textos(node: ast.AST) -> Iterator[str]:
    """Constantes de texto y nombres del subárbol, en minúsculas."""
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            yield sub.value.lower()
        elif isinstance(sub, ast.Name):
            yield sub.id.lower()
        elif isinstance(sub, ast.Attribute):
            yield sub.attr.lower()


def _menciona(node: ast.AST, *palabras: str) -> bool:
    return any(p in t for t in _textos(node) for p in palabras)


def _nombre_llamada(call: ast.Call) -> str:
    f = call.func
    if isinstance(f, ast.Name):
        return f.id
    if isinstance(f, ast.Attribute):
        return f.attr
    return ""


def _llamadas(tree: ast.AST, *nombres: str) -> Iterator[ast.Call]:
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _nombre_llamada(node) in nombres:
            yield node


def _subscripts_con_clave(tree: ast.AST, clave: str) -> Iterator[ast.Subscript]:
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.slice, ast.Constant)
            and node.slice.value == clave
        ):
            yield node


def _primera(code: str, patron: str, cae: bool, node: ast.AST | None, detalle: str) -> list[Evidencia]:
    if node is None:
        return []
    return [Evidencia(patron, cae, getattr(node, "lineno", 1), _fragmento(code, node), detalle)]


# --- EJ-001 -------------------------------------------------------------------------------------


def _pf001(tree: ast.AST, code: str) -> list[Evidencia]:
    """Parámetro page u offset (cae) o cursor (resuelve) en los params de la petición."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            claves = [k.value for k in node.keys if isinstance(k, ast.Constant)]
            if any(k in ("page", "offset") for k in claves):
                return _primera(code, "PF-001", True, node, "params con page/offset")
        if isinstance(node, ast.keyword) and node.arg in ("page", "offset"):
            return _primera(code, "PF-001", True, node.value, f"argumento {node.arg}=")
    cursor = next(_subscripts_con_clave(tree, "cursor"), None) or next(
        (n for n in ast.walk(tree) if isinstance(n, ast.Dict)
         and any(isinstance(k, ast.Constant) and k.value == "cursor" for k in n.keys)), None
    )
    return _primera(code, "PF-001", False, cursor, "pagina con cursor")


def _bloques_429(tree: ast.AST) -> Iterator[ast.If]:
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and any(
            isinstance(c, ast.Constant) and c.value == 429 for c in ast.walk(node.test)
        ):
            yield node


def _pf002(tree: ast.AST, code: str) -> list[Evidencia]:
    """sleep con un número fijo dentro del manejo del 429 (cae) o con un valor calculado."""
    for bloque in _bloques_429(tree):
        for stmt in bloque.body:
            for call in _llamadas(stmt, "sleep"):
                if call.args and isinstance(call.args[0], ast.Constant):
                    return _primera(code, "PF-002", True, call, "espera fija ante un 429")
                if call.args:
                    return _primera(code, "PF-002", False, call, "espera calculada ante un 429")
    return []


def _pf003(tree: ast.AST, code: str) -> list[Evidencia]:
    """Sin ninguna referencia a updated_at no hay forma de elegir la versión más reciente."""
    uso = next(_subscripts_con_clave(tree, "updated_at"), None)
    if uso is not None:
        return _primera(code, "PF-003", False, uso, "usa updated_at")
    entrada = next((n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)), None)
    return _primera(code, "PF-003", True, entrada, "nunca lee updated_at")


def _pf004(tree: ast.AST, code: str) -> list[Evidencia]:
    """float(...) sobre el monto (cae) o Decimal (resuelve)."""
    for call in _llamadas(tree, "float"):
        if _menciona(call, "total", "monto", "amount"):
            return _primera(code, "PF-004", True, call, "convierte el monto con float")
    return _primera(code, "PF-004", False, next(_llamadas(tree, "Decimal"), None), "usa Decimal")


_PARSEO_FECHA = ("fromisoformat", "strptime", "parse", "isoparse", "parsedate_to_datetime")


def _es_fecha_cruda(node: ast.AST) -> bool:
    return isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and node.slice.value in (
        "updated_at", "created_at",
    )


def _pf005(tree: ast.AST, code: str) -> list[Evidencia]:
    """Compara u ordena fechas como texto: `o['updated_at'] > ...` o `key=lambda o: o['updated_at']`."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare) and any(
            isinstance(op, ast.Lt | ast.Gt | ast.LtE | ast.GtE) for op in node.ops
        ) and any(_es_fecha_cruda(x) for x in [node.left, *node.comparators]):
            return _primera(code, "PF-005", True, node, "compara fechas como texto")
        if isinstance(node, ast.Call) and _nombre_llamada(node) in ("max", "min", "sorted", "sort"):
            for kw in node.keywords:
                if kw.arg == "key" and isinstance(kw.value, ast.Lambda) and _es_fecha_cruda(kw.value.body):
                    return _primera(code, "PF-005", True, node, "ordena por la fecha en texto")
    parseo = next(_llamadas(tree, *_PARSEO_FECHA), None)
    return _primera(code, "PF-005", False, parseo, "parsea las fechas antes de comparar")


def _pf006(tree: ast.AST, code: str) -> list[Evidencia]:
    """Parsea fechas pero nunca mira tzinfo: una fecha sin offset queda naive o en hora local."""
    parseo = next(_llamadas(tree, "fromisoformat", "strptime"), None)
    if parseo is None:
        return []
    tz = next(
        (n for n in ast.walk(tree)
         if (isinstance(n, ast.Attribute) and n.attr == "tzinfo")
         or (isinstance(n, ast.keyword) and n.arg == "tzinfo")),
        None,
    )
    if tz is None:
        return _primera(code, "PF-006", True, parseo, "parsea fechas sin revisar tzinfo")
    return _primera(code, "PF-006", False, tz if hasattr(tz, "lineno") else parseo, "revisa tzinfo")


def _pf007(tree: ast.AST, code: str) -> list[Evidencia]:
    """Trata el monto como texto (split/replace/strip sobre total) o lo pasa por str() antes de Decimal."""
    for call in ast.walk(tree):
        if (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr in ("split", "replace", "strip", "partition")
            and _menciona(call.func.value, "total")
        ):
            return _primera(code, "PF-007", True, call, "manipula el monto como texto")
    for call in _llamadas(tree, "Decimal"):
        if call.args and isinstance(call.args[0], ast.Call) and _nombre_llamada(call.args[0]) == "str":
            return _primera(code, "PF-007", False, call, "normaliza el monto con str()")
    return []


def _pf009(tree: ast.AST, code: str) -> list[Evidencia]:
    """int(...) sobre Retry-After (cae) o parseo de fecha HTTP (resuelve)."""
    for call in _llamadas(tree, "int", "float"):
        if _menciona(call, "retry-after", "retry_after"):
            return _primera(code, "PF-009", True, call, "Retry-After convertido con int()")
    fecha_http = next(_llamadas(tree, "parsedate_to_datetime", "parsedate", "strptime"), None)
    if fecha_http is not None and _menciona(tree, "retry-after", "retry_after"):
        return _primera(code, "PF-009", False, fecha_http, "contempla Retry-After como fecha")
    return []


# --- EJ-002 -------------------------------------------------------------------------------------


def _pf010(tree: ast.AST, code: str) -> list[Evidencia]:
    """Deduplica con el id de entrega (cae) en vez del id del evento."""
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Compare)
            and any(isinstance(op, ast.In | ast.NotIn) for op in node.ops)
            and _menciona(node.left, "delivery-id", "delivery_id")
        ):
            return _primera(code, "PF-010", True, node, "deduplica por Kuska-Delivery-Id")
        if (
            isinstance(node, ast.Call)
            and _nombre_llamada(node) == "add"
            and node.args
            and _menciona(node.args[0], "delivery-id", "delivery_id")
        ):
            return _primera(code, "PF-010", True, node, "guarda el Kuska-Delivery-Id como visto")
    evento = next(_subscripts_con_clave(tree, "id"), None)
    return _primera(code, "PF-010", False, evento, "usa el id del evento")


def _pf011(tree: ast.AST, code: str) -> list[Evidencia]:
    """dict(p.split('=') ...) o un dict por comprensión sobre el header: pierde los v1 repetidos."""
    for node in ast.walk(tree):
        es_dict = (isinstance(node, ast.Call) and _nombre_llamada(node) == "dict") or isinstance(node, ast.DictComp)
        if es_dict and next(_llamadas(node, "split", "partition"), None) is not None:
            return _primera(code, "PF-011", True, node, "arma un dict con las partes del header")
    # Forma correcta: dentro de una rama que pregunta por "v1", acumula en una lista.
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and _menciona(node.test, "v1"):
            call = next((c for stmt in node.body for c in _llamadas(stmt, "append")), None)
            if call is not None:
                return _primera(code, "PF-011", False, call, "acumula todos los v1")
    return []


def _pf012(tree: ast.AST, code: str) -> list[Evidencia]:
    """Sin ordenar por `created`, manda el orden de llegada."""
    for call in _llamadas(tree, "sorted", "sort", "max", "min"):
        if _menciona(call, "created"):
            return _primera(code, "PF-012", False, call, "ordena por created")
    if next(_subscripts_con_clave(tree, "created"), None) is None:
        entrada = next((n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)), None)
        return _primera(code, "PF-012", True, entrada, "nunca lee created")
    return []


def _pf013(tree: ast.AST, code: str) -> list[Evidencia]:
    """json.dumps dentro del cálculo del HMAC, directo o a través de una variable."""
    dumps_vars = {
        t.id for n in ast.walk(tree) if isinstance(n, ast.Assign) and any(
            _nombre_llamada(c) == "dumps" for c in _llamadas(n.value, "dumps")
        ) for t in n.targets if isinstance(t, ast.Name)
    }
    for call in _llamadas(tree, "new", "digest", "HMAC"):
        if not _menciona(call.func, "hmac") and _nombre_llamada(call) != "HMAC":
            continue
        if any(_nombre_llamada(c) == "dumps" for c in _llamadas(call, "dumps")) or any(
            isinstance(n, ast.Name) and n.id in dumps_vars for n in ast.walk(call)
        ):
            return _primera(code, "PF-013", True, call, "firma el JSON vuelto a serializar")
        return _primera(code, "PF-013", False, call, "firma el cuerpo recibido")
    return []


def _pf015(tree: ast.AST, code: str) -> list[Evidencia]:
    """headers['Kuska-...'] con el nombre exacto y sin normalizar mayúsculas."""
    lower = next(_llamadas(tree, "lower", "casefold"), None)
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)
            and node.slice.value.startswith("Kuska-")
            and lower is None
        ):
            return _primera(code, "PF-015", True, node, "busca el header con el nombre exacto")
    return _primera(code, "PF-015", False, lower, "normaliza los nombres de header")


def _pf016(tree: ast.AST, code: str) -> list[Evidencia]:
    """Ventana de tiempo sin valor absoluto: `now - t > 300` solo rechaza lo viejo."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Compare):
            continue
        lados = [node.left, *node.comparators]
        con_abs = any(isinstance(x, ast.Call) and _nombre_llamada(x) == "abs" for x in lados)
        resta = any(isinstance(x, ast.BinOp) and isinstance(x.op, ast.Sub) for x in lados)
        umbral = any(
            isinstance(c, ast.Constant) and c.value in (300, 5 * 60) for x in lados for c in ast.walk(x)
        ) or _menciona(node, "tolerance", "tolerancia", "window", "ventana")
        if con_abs and umbral:
            return _primera(code, "PF-016", False, node, "ventana de tiempo en ambos sentidos")
        if resta and umbral:
            return _primera(code, "PF-016", True, node, "solo rechaza timestamps viejos")
    return []


# --- EJ-003 -------------------------------------------------------------------------------------


def _entrada(tree: ast.AST) -> ast.AST | None:
    return next((n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)), None)


def _constantes(tree: ast.AST, valor: object) -> Iterator[ast.Constant]:
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and node.value == valor and type(node.value) is type(valor):
            yield node


def _pf017(tree: ast.AST, code: str) -> list[Evidencia]:
    """Las bajas solo traen sku, deleted y version: sin mirar `deleted`, se lee un name que no está."""
    deleted = next(_constantes(tree, "deleted"), None)
    if deleted is not None:
        return _primera(code, "PF-017", False, deleted, "distingue las bajas por deleted")
    name = next(_subscripts_con_clave(tree, "name"), None)
    return _primera(code, "PF-017", True, name, "lee name sin contemplar las bajas")


def _pf018(tree: ast.AST, code: str) -> list[Evidencia]:
    """El precio puede llegar como objeto `{amount, currency}`."""
    amount = next(_constantes(tree, "amount"), None)
    if amount is not None:
        return _primera(code, "PF-018", False, amount, "contempla el precio como objeto")
    price = next(_subscripts_con_clave(tree, "price"), None)
    return _primera(code, "PF-018", True, price, "convierte price asumiendo que es texto")


def _pf019(tree: ast.AST, code: str) -> list[Evidencia]:
    """`stock or 0` convierte el stock desconocido en agotado; `is None` lo conserva."""
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.BoolOp)
            and isinstance(node.op, ast.Or)
            and _menciona(node, "stock")
            and any(isinstance(v, ast.Constant) and v.value == 0 for v in node.values)
        ):
            return _primera(code, "PF-019", True, node, "stock nulo convertido en 0")
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Compare)
            and any(isinstance(op, ast.Is | ast.IsNot) for op in node.ops)
            and any(isinstance(c, ast.Constant) and c.value is None for c in node.comparators)
            and _menciona(node, "stock")
        ):
            return _primera(code, "PF-019", False, node, "conserva el stock desconocido como None")
    return []


def _pf020(tree: ast.AST, code: str) -> list[Evidencia]:
    """Sin comparar `version`, manda el orden de llegada."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare) and _menciona(node, "version"):
            return _primera(code, "PF-020", False, node, "compara versiones")
    for call in _llamadas(tree, "max"):
        if _menciona(call, "version"):
            return _primera(code, "PF-020", False, call, "elige por la versión más alta")
    return _primera(code, "PF-020", True, _entrada(tree), "nunca compara version")


def _pf021(tree: ast.AST, code: str) -> list[Evidencia]:
    """`del catalog[sku]` falla con la baja de un producto que nunca estuvo."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Delete) and any(isinstance(t, ast.Subscript) for t in node.targets):
            return _primera(code, "PF-021", True, node, "borra con del sin comprobar que exista")
    for call in _llamadas(tree, "pop"):
        if len(call.args) == 2:
            return _primera(code, "PF-021", False, call, "borra con pop y un valor por defecto")
    return []


def _pf022(tree: ast.AST, code: str) -> list[Evidencia]:
    """Sin una rama para el 410, un token vencido termina en error."""
    rama = next(_constantes(tree, 410), None)
    if rama is not None:
        return _primera(code, "PF-022", False, rama, "maneja el token vencido (410)")
    return _primera(code, "PF-022", True, _entrada(tree), "no contempla el 410")


def _pf023(tree: ast.AST, code: str) -> list[Evidencia]:
    """`if not changes: break` corta en una página vacía aunque `has_more` sea true."""
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.UnaryOp)
            and isinstance(node.test.op, ast.Not)
            and _menciona(node.test, "changes", "cambios")
            and any(isinstance(s, ast.Break | ast.Return) for s in node.body)
        ):
            return _primera(code, "PF-023", True, node, "corta cuando una página llega vacía")
    has_more = next(_constantes(tree, "has_more"), None)
    return _primera(code, "PF-023", False, has_more, "sigue has_more")


DETECTORES: dict[str, Callable[[ast.AST, str], list[Evidencia]]] = {
    "PF-001": _pf001,
    "PF-002": _pf002,
    "PF-003": _pf003,
    "PF-004": _pf004,
    "PF-005": _pf005,
    "PF-006": _pf006,
    "PF-007": _pf007,
    "PF-009": _pf009,
    "PF-010": _pf010,
    "PF-011": _pf011,
    "PF-012": _pf012,
    "PF-013": _pf013,
    "PF-015": _pf015,
    "PF-016": _pf016,
    "PF-017": _pf017,
    "PF-018": _pf018,
    "PF-019": _pf019,
    "PF-020": _pf020,
    "PF-021": _pf021,
    "PF-022": _pf022,
    "PF-023": _pf023,
}

# Patrones que dependen del flujo de datos o del comportamiento en ejecución: el AST no basta.
NO_DETECTABLES = {
    "PF-008": "el contador de 429 por página depende del alcance y del flujo de la variable",
    "PF-014": "rechazar un tipo desconocido depende de las ramas que se ejecutan con cada evento",
}


def analizar(code: str, patrones: list[str] | None = None) -> list[Evidencia]:
    """Evidencia AST para los patrones pedidos (por defecto, todos los detectables)."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return []
    ids = patrones if patrones is not None else list(DETECTORES)
    evidencia: list[Evidencia] = []
    for pid in ids:
        detector = DETECTORES.get(pid)
        if detector is not None:
            evidencia.extend(detector(tree, code))
    return evidencia
