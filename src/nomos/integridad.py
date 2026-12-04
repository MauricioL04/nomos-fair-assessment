"""Alertas deterministas de autoría para revisión humana; nunca modifica puntajes."""

from __future__ import annotations

import ast
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal

from nomos.agents.assistant import exercise_statement
from nomos.config import EXERCISES_DIR
from nomos.orchestrator.state import EventoIntegridad

VERSION_POLITICA = "integridad-2026-11-21.2"
# Versión del texto de `pantalla-camara` (web/index.html): la que queda guardada al aceptar.
CONSENTIMIENTO_CAMARA_VERSION = "camara-2026-11-21.2"
PREFIJO_INTEGRIDAD = "integridad"
UMBRAL_COINCIDENCIA = 0.80
MAX_PREGUNTAS_AUTORIA = 2
MIN_LINEAS_BLOQUE = 3
MAX_EVENTOS_LOTE = 100
MAX_EVENTOS_SESION = 5000
MAX_TEXTO_PEGADO = 50_000
MIN_CHARS_HUELLA = 200
SEMILLA_INTEGRIDAD = 20261027
# Cámara opcional (§2.11): episodios que el navegador cuenta en local; `camara` es solo el estado.
# v2 (ADR-P21v2): la orientación solo vale con el consentimiento de nivel `orientacion`.
TIPOS_ORIENTACION = frozenset({"cabeza_girada", "mirada_fuera"})
TIPOS_CAMARA = frozenset({"rostro_ausente", "mas_de_un_rostro", "camara"}) | TIPOS_ORIENTACION
NOTA_DETECTOR = ("El recall del detector varía por tono de piel (94.7-100 %) y por región "
                 "(92.5-100 %), medido con pocas imágenes; una ausencia puede ser un error del "
                 "detector o mala luz.")
NOTA_R8 = "Otra persona en cuadro no prueba que haya recibido ayuda."
NOTA_ORIENTACION = ("La orientación se estima sin calibrar y con un error del orden del tamaño de la "
                    "pantalla; es peor con poca luz, con gafas y con ciertos grupos. Girar la cabeza o "
                    "mirar fuera de la pantalla no prueba que haya recibido ayuda.")


@dataclass(frozen=True)
class Politica:
    version: str = VERSION_POLITICA
    coincidencia: float = UMBRAL_COINCIDENCIA
    r1_chars: int = 200
    r1_lineas: int = 5
    r2_chars: int = 150
    r3_salida_s: float = 15
    r3_ventana_s: float = 120
    r3_chars: int = 80
    r4_cps: float = 25
    r5_min_rasgos: int = 1
    r6_salida_s: float | None = None
    # R7 es solo contexto (decisión de Mauricio, 20/11): la simulación de C4 mostró que alertar por
    # ausencia castiga al grupo con peor recall del detector. Las ausencias de al menos este largo se
    # muestran al evaluador, pero no alertan ni mandan a revisión humana. R8 sí alerta.
    r7_ausencia_s: float = 10
    r8_multiples_s: float = 3
    # R9 y R10 (ADR-P21v2) son solo contexto, como R7 (decisión de Mauricio, 21/11): en CV-B3 la tasa
    # honesta fue 46 % (R9) y 34.5 % (R10) frente al tope del 10 % (§2.11, Decisión 4). Los episodios
    # de al menos este largo se muestran con NOTA_ORIENTACION, sin alerta ni revisión humana.
    r9_cabeza_s: float = 10
    r10_mirada_s: float = 10
    max_preguntas_autoria: int = MAX_PREGUNTAS_AUTORIA
    min_lineas_bloque: int = MIN_LINEAS_BLOQUE


POLITICA = Politica()
Origen = Literal["asistente", "enunciado", "propio", "externo"]

RAICES: dict[str, tuple[str, ...]] = {
    "<bucle>": ("bucle", "recorr", "itera", "iter", "loop", "for", "while"),
    "<excepcion>": ("excepci", "error", "falla", "lanza", "captur", "try", "except"),
    "<condicion>": ("condici", "verific", "valid", "if"),
    "<diccionario>": ("diccionario", "dict", "clave", "mapa"),
    "<orden>": ("orden", "sort"),
    "<espera>": ("esper", "pausa", "sleep"),
}
_GENERICOS = {"self", "return", "none", "true", "false", "print", "range"}
_PALABRAS_COMPLETAS = {"if", "for", "try", "iter", "while", "loop", "except",
                       "dict", "sort", "sleep"}


@dataclass(frozen=True)
class Bloque:
    nombre: str
    inicio: int
    fin: int
    rasgos: tuple[str, ...]


def _cuenta(n: int, singular: str, plural: str) -> str:
    """«1 línea», «40 líneas»: el motivo lo lee el evaluador tal cual."""
    return f"{n} {singular if n == 1 else plural}"


def _sin_tildes(texto: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", texto.lower())
                   if unicodedata.category(c) != "Mn")


def rasgos(nodo: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[str, ...]:
    nombres = [nodo.name]
    construcciones = set()
    for n in ast.walk(nodo):
        if isinstance(n, ast.arg):
            nombres.append(n.arg)
        elif isinstance(n, ast.Name):
            nombres.append(n.id)
        elif isinstance(n, ast.Attribute):
            nombres.append(n.attr)
        if isinstance(n, (ast.For, ast.AsyncFor, ast.While, ast.comprehension)):
            construcciones.add("<bucle>")
        if isinstance(n, (ast.Try, ast.TryStar, ast.Raise)):
            construcciones.add("<excepcion>")
        if isinstance(n, ast.If):
            construcciones.add("<condicion>")
        if isinstance(n, (ast.Dict, ast.DictComp)):
            construcciones.add("<diccionario>")
        if isinstance(n, ast.Call):
            funcion = n.func.id if isinstance(n.func, ast.Name) else (
                n.func.attr if isinstance(n.func, ast.Attribute) else "")
            if funcion == "dict":
                construcciones.add("<diccionario>")
            elif funcion in {"sort", "sorted"}:
                construcciones.add("<orden>")
            elif funcion == "sleep":
                construcciones.add("<espera>")
    identificadores = set()
    for nombre in nombres:
        # camelCase, siglas HTTP y snake_case, antes de pasar a minúsculas.
        partes = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", nombre)
        partes = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", partes)
        identificadores.update(p for p in _sin_tildes(partes).split("_")
                               if len(p) >= 4 and p not in _GENERICOS)
    return tuple(sorted(identificadores | construcciones))


def bloques_autoria(
    codigo: str, *, sugerencias: Sequence[str], inicial: str, politica: Politica = POLITICA,
) -> list[Bloque] | None:
    try:
        arbol = ast.parse(codigo)
    except (SyntaxError, ValueError):
        return None
    try:
        inicial_ast = ast.parse(inicial)
    except (SyntaxError, ValueError):
        inicial_ast = ast.Module(body=[], type_ignores=[])
    funciones = (ast.FunctionDef, ast.AsyncFunctionDef)
    inicial_lineas = inicial.splitlines()
    originales = {tuple(normalizar("\n".join(inicial_lineas[n.lineno - 1:n.end_lineno])))
                  for n in ast.walk(inicial_ast) if isinstance(n, funciones)}
    lineas = codigo.splitlines()
    bloques = []
    for n in ast.walk(arbol):
        if not isinstance(n, funciones) or n.end_lineno - n.lineno + 1 < politica.min_lineas_bloque:
            continue
        fragmento = normalizar("\n".join(lineas[n.lineno - 1:n.end_lineno]))
        if tuple(fragmento) in originales or any(
            _coincide(fragmento, s, politica.coincidencia) for s in sugerencias
        ):
            continue
        bloques.append(Bloque(n.name, n.lineno, n.end_lineno, rasgos(n)))
    return sorted(bloques, key=lambda b: (-(b.fin - b.inicio + 1), b.inicio))[:politica.max_preguntas_autoria]


def mencionados(bloque: Bloque, respuesta: str) -> list[str]:
    # El candidato puede citar el nombre completo: mismos cortes que en rasgos().
    respuesta = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", respuesta)
    respuesta = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", respuesta)
    respuesta = _sin_tildes(respuesta).replace("_", " ")
    return [r for r in bloque.rasgos if any(
        re.search(r"\b" + re.escape(raiz)
                  + (r"\b" if r in RAICES and raiz in _PALABRAS_COMPLETAS else ""), respuesta)
        for raiz in RAICES.get(r, (r,))
    )]


def pregunta_autoria(bloque: Bloque) -> str:
    return (f"En tu código está la función `{bloque.nombre}` (líneas {bloque.inicio}-{bloque.fin}). "
            "Explícame con tus palabras qué hace y por qué está escrita así.")


def normalizar(texto: str) -> list[str]:
    return [linea.strip() for linea in texto.splitlines() if linea.strip()]


def _coincide(lineas: list[str], fuente: str, umbral: float) -> bool:
    origen = set(normalizar(fuente))
    return bool(lineas) and sum(l in origen for l in lineas) / len(lineas) >= umbral


def origen_pegado(
    texto: str, *, sugerencias: Sequence[str], enunciado: str, inicial: str,
    codigo: str, politica: Politica = POLITICA,
) -> Origen:
    lineas = normalizar(texto)
    if not lineas:
        return "propio"
    if any(_coincide(lineas, s, politica.coincidencia) for s in sugerencias):
        return "asistente"
    if any(_coincide(lineas, s, politica.coincidencia) for s in (enunciado, inicial)):
        return "enunciado"
    return "propio" if _coincide(lineas, codigo, politica.coincidencia) else "externo"


def _sugerencias(view: dict) -> list[str]:
    return [e["payload"].get("text", "") for e in (view.get("artifact") or {}).get("events", [])
            if e["kind"] == "suggestion"]


def registrar(
    view: dict, evento: Mapping[str, Any], *, ts: datetime, exercises_dir: Path = EXERCISES_DIR,
) -> EventoIntegridad:
    tipo = evento["tipo"]
    if tipo == "pegado":
        texto = evento["texto"]
        enunciado, inicial = exercise_statement(view["exercise_id"], exercises_dir)
        lineas = normalizar(texto)
        datos = {"zona": evento["zona"], "chars": len(texto), "lineas": len(lineas),
                 "origen": origen_pegado(texto, sugerencias=_sugerencias(view), enunciado=enunciado,
                                         inicial=inicial,
                                         codigo=(view.get("artifact") or {}).get("final_code", ""))}
        normalizado = "\n".join(lineas)
        if len(normalizado) >= MIN_CHARS_HUELLA:
            datos["huella"] = sha256(normalizado.encode("utf-8")).hexdigest()[:12]
    else:
        campos = {"copia": ("zona", "chars"), "tecleo": ("chars", "max_cps"),
                  "salida": ("causa", "duracion_ms"), "pantalla_completa": ("estado",),
                  "rostro_ausente": ("duracion_ms",), "mas_de_un_rostro": ("duracion_ms",),
                  "cabeza_girada": ("duracion_ms",), "mirada_fuera": ("duracion_ms",),
                  "camara": ("estado",)}
        datos = {k: evento[k] for k in campos[tipo]}
    return EventoIntegridad(ts=ts, t_cliente=evento["t"], tipo=tipo, datos=datos)


def informe(
    view: dict, *, exercises_dir: Path = EXERCISES_DIR, politica: Politica = POLITICA,
) -> dict:
    registro = view.get("integridad") or {}
    todos = sorted(registro.get("eventos", []), key=lambda e: e["t_cliente"])
    # La cámara no entra al contexto: el evaluador no debe deducir quién la activó (A-17).
    # Sus episodios solo producen R8 (alerta) y el contexto de R7, R9 y R10; el estado `camara` nunca alerta.
    eventos = [e for e in todos if e["tipo"] not in TIPOS_CAMARA]
    alertas = []
    contexto = {"salidas": 0, "segundos_fuera": 0.0, "salidas_pantalla_completa": 0,
                "copias": Counter(), "pegados_por_origen": Counter(), "max_cps": 0,
                "eventos": len(eventos), "truncado": registro.get("truncado", False)}

    def alerta(regla, motivo, evidencia):
        alertas.append({"regla": regla, "motivo": motivo, "evidencia": evidencia})

    artifact = view.get("artifact") or {}
    interacciones = artifact.get("events", [])

    def instante(value):
        return value if isinstance(value, datetime) else datetime.fromisoformat(value)

    edits = sorted((e for e in interacciones if e["kind"] == "edit"),
                   key=lambda e: instante(e["ts"]))
    previo = None
    for edit in edits:
        ts = instante(edit["ts"])
        # El frontend envía tecleo y pegados antes de cada PUT (web/app.js).
        explicado = sum(
            e["datos"]["chars"] for e in eventos
            if (e["tipo"] == "tecleo"
                or (e["tipo"] == "pegado" and e["datos"].get("zona") == "editor"))
            and (previo is None or instante(e["ts"]) > previo) and instante(e["ts"]) <= ts
        )
        inserted = edit["payload"].get("inserted", 0)
        if inserted - explicado >= politica.r1_chars and not registro.get("truncado"):
            alerta("R1b_insercion_sin_origen", "Inserción sin tecleo ni pegado que la expliquen",
                   {"ts": ts.isoformat(), "inserted": inserted, "explicado": explicado})
        previo = ts
    total = sum(e["payload"].get("inserted", 0) for e in edits)
    if total >= politica.r1_chars and not any(e["tipo"] in {"tecleo", "pegado"} for e in eventos):
        alerta("R1c_sin_telemetria", "Inserciones sin telemetría de escritura",
               {"inserted": total})

    # R7, R9 y R10: solo contexto; sin episodios largos la clave no aparece (A-17).
    for tipo, umbral_s, clave, nota, fecha in (
        ("rostro_ausente", politica.r7_ausencia_s, "r7_rostro_ausente", NOTA_DETECTOR, "20/11/2026"),
        ("cabeza_girada", politica.r9_cabeza_s, "r9_cabeza_girada", NOTA_ORIENTACION, "21/11/2026"),
        ("mirada_fuera", politica.r10_mirada_s, "r10_mirada_fuera", NOTA_ORIENTACION, "21/11/2026"),
    ):
        largos = [{"t_cliente": e["t_cliente"], "duracion_ms": e["datos"]["duracion_ms"]} for e in todos
                  if e["tipo"] == tipo and e["datos"]["duracion_ms"] >= umbral_s * 1000]
        if largos:
            contexto[clave] = {
                "episodios": len(largos), "segundos": sum(a["duracion_ms"] for a in largos) / 1000,
                "detalle": largos, "nota": nota,
                "alerta": f"No genera alerta ni revisión humana (decisión del {fecha})."}
    # Episodios de cámara que alertan: tipo -> (umbral en s, regla, motivo, notas).
    reglas_camara = {
        "mas_de_un_rostro": (politica.r8_multiples_s, "R8_mas_de_un_rostro",
                             "Más de un rostro en cuadro", [NOTA_DETECTOR, NOTA_R8]),
    }
    for ev in todos:
        if ev["tipo"] not in reglas_camara:
            continue
        umbral_s, regla, motivo, notas = reglas_camara[ev["tipo"]]
        if ev["datos"]["duracion_ms"] >= umbral_s * 1000:
            alertas.append({"regla": regla,
                            "motivo": f"{motivo} durante {ev['datos']['duracion_ms'] / 1000:g} s",
                            "evidencia": {"t_cliente": ev["t_cliente"], **ev["datos"]},
                            "notas": list(notas)})

    salidas = [e["t_cliente"] for e in eventos if e["tipo"] == "salida"
               and e["datos"]["duracion_ms"] >= politica.r3_salida_s * 1000]
    for ev in eventos:
        datos, tipo, t = ev["datos"], ev["tipo"], ev["t_cliente"]
        evidencia = {"t_cliente": t, **datos}
        if tipo == "salida":
            contexto["salidas"] += 1
            contexto["segundos_fuera"] += datos["duracion_ms"] / 1000
            if politica.r6_salida_s is not None and datos["duracion_ms"] >= politica.r6_salida_s * 1000:
                alerta("R6_salida_larga", "Salida prolongada (política experimental)", evidencia)
        elif tipo == "copia":
            contexto["copias"][datos["zona"]] += 1
        elif tipo == "pantalla_completa":
            contexto["salidas_pantalla_completa"] += datos["estado"] == "salida"
        elif tipo == "tecleo":
            contexto["max_cps"] = max(contexto["max_cps"], datos["max_cps"])
            if datos["max_cps"] >= politica.r4_cps:
                alerta("R4_rafaga", f"Ráfaga de {datos['max_cps']} caracteres/s", evidencia)
        elif tipo == "pegado":
            contexto["pegados_por_origen"][datos["origen"]] += 1
            if datos["origen"] != "externo":
                continue
            if datos["zona"] == "editor" and (
                datos["chars"] >= politica.r1_chars or datos["lineas"] >= politica.r1_lineas
            ):
                alerta("R1_pegado_externo",
                       f"Pegado externo de {_cuenta(datos['chars'], 'carácter', 'caracteres')} "
                       f"({_cuenta(datos['lineas'], 'línea', 'líneas')}) en el editor",
                       evidencia)
            if datos["zona"] == "respuesta" and datos["chars"] >= politica.r2_chars:
                alerta("R2_respuesta_pegada", "Respuesta pegada desde una fuente externa", evidencia)
            previas = [s for s in salidas if 0 <= t - s <= politica.r3_ventana_s * 1000]
            if datos["zona"] in {"editor", "respuesta"} and datos["chars"] >= politica.r3_chars and previas:
                alerta("R3_salida_y_pegado", "Pegado externo después de salir de la página",
                       {**evidencia, "t_salida": previas[-1]})
    contexto["copias"] = dict(contexto["copias"])
    contexto["pegados_por_origen"] = dict(contexto["pegados_por_origen"])
    _, inicial = exercise_statement(view["exercise_id"], exercises_dir) if view.get("exercise_id") else ("", "")
    bloques = bloques_autoria((view.get("artifact") or {}).get("final_code", ""),
                             sugerencias=_sugerencias(view), inicial=inicial, politica=politica)
    contexto["codigo_parseable"] = bloques is not None
    por_id = {f"{PREFIJO_INTEGRIDAD}:{b.nombre}:{b.inicio}": b for b in bloques or []}
    transcript = view.get("transcript") or []
    contexto["explicaciones_sin_identificadores"] = 0
    for i, (pregunta, respuesta) in enumerate(pairwise(transcript)):
        qid = pregunta.get("question_node_id") or ""
        if (pregunta["speaker"] != "interviewer" or respuesta["speaker"] != "candidate"
                or not qid.startswith(f"{PREFIJO_INTEGRIDAD}:")):
            continue
        bloque = por_id.get(qid)
        rasgos_mencionados = mencionados(bloque, respuesta["text"]) if bloque else []
        concretos = [r for r in rasgos_mencionados if r not in RAICES]
        if bloque and concretos == []:
            contexto["explicaciones_sin_identificadores"] += 1
        if bloque and len(rasgos_mencionados) < politica.r5_min_rasgos:
            alerta("R5_explicacion_incoherente", "La explicación no menciona rasgos del bloque",
                   {"bloque": bloque.nombre, "lineas": [bloque.inicio, bloque.fin],
                    "rasgos": list(bloque.rasgos), "turno": i + 1})
    return {"politica": politica.version, "revision_humana": bool(alertas), "alertas": alertas,
            "contexto": contexto, "revision": registro.get("revision"),
            # Sesiones guardadas antes del historial solo traen la vigente.
            "revisiones": registro.get("revisiones") or ([registro["revision"]] if registro.get("revision") else []),
            "nota": "Las alertas no modifican S1, S2, S3 ni el puntaje; solo piden revisión humana."}
