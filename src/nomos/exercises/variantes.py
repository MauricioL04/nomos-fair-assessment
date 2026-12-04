"""Generación offline de borradores y compuertas locales del banco."""

from __future__ import annotations

import argparse
import ast
import csv
import io
import json
import re
import shutil
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator

from nomos.agents.code_analysis import DETECTORES, analizar
from nomos.agents.common import (
    ChatLLM,
    anchors_for_question,
    ask_json,
    question_meta,
    questions_probing,
)
from nomos.config import EXERCISES_DIR, Settings
from nomos.exercises.banco import (
    FichaEjercicio,
    Nivel,
    cargar_banco,
    huella_archivos,
    nombres_archivos,
)
from nomos.graph.loader import GRAPH_DIR, read_nodes, read_relationships
from nomos.llm.presupuesto import Presupuesto, TopeAlcanzado
from nomos.sandbox.runner import run_tests

SYSTEM_PROMPT = """Genera una variante de un ejercicio backend en español neutro.
Solo cambia el dominio narrativo, entidades, campos de negocio, datos, valores e ids.
Conserva la mecánica de cada PF pedida. Quita las trampas no pedidas con sus tests.
Conserva estructura de archivos, modo e inyección client, sleep y now; api_viva conserva
su API oculta. Ningún contrato sin especificar: cada trampa se descubre en el enunciado,
en ejemplos o explorando. Incluye una tabla de tipos de salida. Los tests públicos no
revelan trampas. La API oculta no aparece en el enunciado; es determinista, sin azar,
reloj real ni estado global de módulo. Usa contenido neutro: sin personas, empresas
reales, lugares ni referencias culturales que favorezcan a un grupo.
Guía: bajo, 2–4 trampas de conceptos básicos o directos, pistas explícitas; medio,
5–7 trampas, algunas solo en datos o exploración; alto, todas las trampas de la base,
las de datos solo se descubren explorando. La ingenua es la referencia con cada trampa
pedida mal resuelta. Entrega solo JSON que cumpla el esquema recibido, sin campos extra.
"""


class PreguntaGenerada(BaseModel):
    model_config = ConfigDict(extra="forbid")

    texto: str = Field(min_length=1)
    bloom: str = Field(min_length=1)
    dificultad: str = Field(min_length=1)
    sondea: str
    anclas: dict[str, dict[str, str]]

    @field_validator("anclas")
    @classmethod
    def anclas_completas(cls, valor):
        if not valor or any(
            not criterio or set(niveles) != {"0", "1", "2", "3"}
            or any(not texto.strip() for texto in niveles.values())
            for criterio, niveles in valor.items()
        ):
            raise ValueError("Cada criterio necesita anclas 0–3 con texto")
        return valor


class RespuestaGenerador(BaseModel):
    model_config = ConfigDict(extra="forbid")

    titulo: str = Field(min_length=1)
    terminos: list[str] = Field(min_length=1)
    duracion_min: int = Field(ge=10, le=180)
    conceptos: list[str]
    archivos: dict[str, str]
    tests_por_trampa: dict[str, list[str]]
    preguntas: list[PreguntaGenerada] = Field(min_length=1)


def _nombre_seguro(nombre: str) -> bool:
    return bool(nombre) and nombre not in {".", ".."} and not re.search(r"[\\/:]", nombre)


def construir_mensajes(
    base_dir: Path, *, nivel: Nivel, dominio: str, trampas: list[str], graph_dir: Path,
) -> list[dict[str, str]]:
    base = FichaEjercicio.model_validate_json((base_dir / "exercise.json").read_text(encoding="utf-8"))
    preguntas = sorted({q for pf in trampas
                        for q in questions_probing(pf, graph_dir, exercise_id=base.id)})
    datos = {
        "base": base.model_dump(
            mode="json", exclude={"revision_humana", "validacion_one_shot", "nota_estado"},
        ),
        "nivel": nivel, "dominio": dominio,
        "archivos": {nombre: (base_dir / nombre).read_text(encoding="utf-8")
                     for nombre in nombres_archivos(base)},
        "trampas": [r for r in read_nodes(graph_dir)["PatronFalloIA"] if r["id"] in trampas],
        "preguntas": [{**question_meta(q, graph_dir), "anclas": anchors_for_question(q, graph_dir)}
                      for q in preguntas],
        "esquema": RespuestaGenerador.model_json_schema(),
    }
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(datos, ensure_ascii=False)}]


def _destino(base: FichaEjercicio, nuevo_id: str, nivel: Nivel, trampas: list[str],
             exercises_dir: Path, graph_dir: Path) -> Path:
    if not re.fullmatch(r"EJ-\d{3}-V\d{2}", nuevo_id):
        raise ValueError("Id de variante inválido")
    if nivel not in ("bajo", "medio", "alto"):
        raise ValueError("Nivel desconocido")
    if not trampas or len(set(trampas)) != len(trampas) or not set(trampas) <= set(base.trampas_ia):
        raise ValueError("Las trampas deben ser un subconjunto de las de la base, sin repetir")
    d = exercises_dir / nuevo_id
    if d.exists() or any(r["id"] == nuevo_id for r in read_nodes(graph_dir)["Ejercicio"]):
        raise ValueError(f"El id {nuevo_id} ya existe")
    return d


def generar(
    base_id: str, nuevo_id: str, *, nivel: Nivel, dominio: str, trampas: list[str],
    llm: ChatLLM, model: str, exercises_dir: Path, graph_dir: Path,
) -> Path:
    base = cargar_banco(exercises_dir)[base_id]
    _destino(base, nuevo_id, nivel, trampas, exercises_dir, graph_dir)
    mensajes = construir_mensajes(exercises_dir / base_id, nivel=nivel, dominio=dominio,
                                  trampas=trampas, graph_dir=graph_dir)
    resp = RespuestaGenerador.model_validate(ask_json(
        llm, role="exercise_generator", model=model,
        system=mensajes[0]["content"], user=mensajes[1]["content"],
    ))
    return escribir_variante(resp, base=base, nuevo_id=nuevo_id, nivel=nivel, trampas=trampas,
                             exercises_dir=exercises_dir, graph_dir=graph_dir, modelo=model)


def _filas_csv(path: Path, filas: list[dict[str, str]]) -> bytes:
    with path.open(encoding="utf-8", newline="") as f:
        campos = next(csv.reader(f))
    salida = io.StringIO(newline="")
    csv.DictWriter(salida, fieldnames=campos).writerows(filas)
    return salida.getvalue().encode("utf-8")


def escribir_variante(
    resp: RespuestaGenerador, *, base: FichaEjercicio, nuevo_id: str, nivel: Nivel,
    trampas: list[str], exercises_dir: Path, graph_dir: Path, modelo: str | None = None,
) -> Path:
    d = _destino(base, nuevo_id, nivel, trampas, exercises_dir, graph_dir)
    if not set(resp.conceptos) <= set(base.conceptos):
        raise ValueError("Conceptos ajenos a la base")
    nombres = {*nombres_archivos(base), "naive_solution.py"}
    if set(resp.archivos) != nombres or not all(_nombre_seguro(n) for n in nombres):
        raise ValueError("Archivos faltantes, ajenos o con rutas inválidas")
    if (set(resp.tests_por_trampa) != set(trampas)
            or any(not tests for tests in resp.tests_por_trampa.values())
            or {q.sondea for q in resp.preguntas} != set(trampas)):
        raise ValueError("Cada trampa pedida necesita tests y preguntas propios")
    meta = base.model_dump(mode="json")
    meta.update(id=nuevo_id, titulo=resp.titulo, nivel=nivel, base=base.id,
                conceptos=resp.conceptos, trampas_ia=trampas, terminos=resp.terminos,
                duracion_min=resp.duracion_min, tests_por_trampa=resp.tests_por_trampa,
                solucion_ingenua="naive_solution.py", estado="borrador", nota_estado="",
                revision_humana=None, validacion_one_shot=None, modelo_generador=modelo)
    ficha = FichaEjercicio.model_validate(meta)
    nodos = read_nodes(graph_dir)
    filas_ej = [{"id": nuevo_id, "titulo": ficha.titulo, "perfil": ficha.perfil,
                 "nivel": nivel, "base": base.id}]
    relaciones = []

    def enlazar(origen, id_origen, tipo, destino, id_destino):
        relaciones.append({
            "from_label": origen, "from_id": id_origen, "type": tipo,
            "to_label": destino, "to_id": id_destino,
        })

    for concepto in resp.conceptos:
        enlazar("Ejercicio", nuevo_id, "REQUIERE", "Concepto", concepto)
    for pf in trampas:
        enlazar("Ejercicio", nuevo_id, "TIENE_TRAMPA", "PatronFalloIA", pf)
    siguiente = max(int(r["id"].removeprefix("Q-")) for r in nodos["Pregunta"]) + 1
    preguntas, anclas = [], []
    for i, pregunta in enumerate(resp.preguntas, siguiente):
        qid = f"Q-{i:03d}"
        preguntas.append({
            "id": qid, "texto": pregunta.texto, "bloom": pregunta.bloom,
            "dificultad": pregunta.dificultad, "ejercicio": nuevo_id,
        })
        enlazar("Pregunta", qid, "SONDEA", "PatronFalloIA", pregunta.sondea)
        for criterio, niveles in pregunta.anclas.items():
            if not re.fullmatch(r"[a-z][a-z0-9_]*", criterio):
                raise ValueError("Criterio de ancla inválido")
            for k, texto in niveles.items():
                aid = f"A-{i:03d}-{criterio}-{k}" if len(pregunta.anclas) > 1 else f"A-{i:03d}-{k}"
                anclas.append({
                    "id": aid, "pregunta": qid, "criterio": criterio, "nivel": k, "texto": texto,
                })
                enlazar("Pregunta", qid, "TIENE_ANCLA", "AnclaRubrica", aid)
    cambios = {graph_dir / "nodes" / "Ejercicio.csv": filas_ej,
               graph_dir / "nodes" / "Pregunta.csv": preguntas,
               graph_dir / "nodes" / "AnclaRubrica.csv": anclas,
               graph_dir / "relationships.csv": relaciones}
    for etiqueta, filas in (("Pregunta", preguntas), ("AnclaRubrica", anclas)):
        if {r["id"] for r in nodos[etiqueta]} & {r["id"] for r in filas}:
            raise ValueError(f"Colisión de ids en {etiqueta}")
    anexos = {p: _filas_csv(p, filas) for p, filas in cambios.items()}
    originales = {p: p.read_bytes() for p in cambios}
    d.mkdir()
    try:
        for nombre, contenido in resp.archivos.items():
            (d / nombre).write_text(contenido, encoding="utf-8")
        (d / "exercise.json").write_text(ficha.model_dump_json(indent=2) + "\n", encoding="utf-8")
        for p, datos in anexos.items():
            with p.open("ab") as f:
                if originales[p] and not originales[p].endswith(b"\n"):
                    f.write(b"\n")
                f.write(datos)
    except OSError:
        for p, datos in originales.items():
            p.write_bytes(datos)
        shutil.rmtree(d)
        raise
    return d


def verificar(exercise_dir: Path, *, graph_dir: Path, use_docker: bool = True) -> dict:
    errores: list[str] = []
    cobertura: dict[str, bool] = {}
    resultado = {"errores": errores, "cobertura_detectores": cobertura}
    try:
        ficha = FichaEjercicio.model_validate_json(
            (exercise_dir / "exercise.json").read_text(encoding="utf-8")
        )
        cobertura.update(dict.fromkeys((pf for pf in ficha.trampas_ia if pf in DETECTORES), False))
        if ficha.id != exercise_dir.name:
            errores.append("El id no coincide con la carpeta")
        if not ficha.solucion_ingenua:
            errores.append("Falta la solución ingenua")
        nombres = [*nombres_archivos(ficha), *([ficha.solucion_ingenua] if ficha.solucion_ingenua else [])]
        for nombre in nombres:
            if not _nombre_seguro(nombre) or not (exercise_dir / nombre).is_file():
                errores.append(f"Archivo faltante o inválido: {nombre}")
        if errores:
            return resultado
        huella_archivos(exercise_dir, ficha)
        ocultos = ast.parse((exercise_dir / ficha.tests_ocultos).read_text(encoding="utf-8"))
        tests = {n.name for n in ocultos.body if isinstance(n, ast.FunctionDef)
                 and n.name.startswith("test_")}
        for pf in ficha.trampas_ia:
            pedidos = ficha.tests_por_trampa.get(pf, [])
            if not pedidos or not set(pedidos) <= tests:
                errores.append(f"{pf}: tests_por_trampa ausentes o inexistentes")
        ref = (exercise_dir / ficha.solucion_referencia).read_text(encoding="utf-8")
        ingenua = (exercise_dir / ficha.solucion_ingenua).read_text(encoding="utf-8")
        for e in analizar(ref, ficha.trampas_ia):
            if e.cae:
                errores.append(f"La referencia cae en {e.patron}")
        for e in analizar(ingenua, ficha.trampas_ia):
            cobertura[e.patron] = cobertura.get(e.patron, False) or e.cae
        nodos, rels = read_nodes(graph_dir), read_relationships(graph_dir)
        ids = {etiqueta: {r["id"] for r in filas} for etiqueta, filas in nodos.items()}
        for r in rels:
            if (r["from_id"] not in ids.get(r["from_label"], set())
                    or r["to_id"] not in ids.get(r["to_label"], set())):
                errores.append(f"Grafo: relación hacia nodo inexistente: {r}")
        if errores:
            return resultado
        enlaces = {(r["from_id"], r["to_id"]) for r in rels if r["type"] == "TIENE_ANCLA"}
        if sum(r["id"] == ficha.id for r in nodos["Ejercicio"]) != 1:
            errores.append("El id debe aparecer una sola vez en el grafo")
        for tipo, ids in (("TIENE_TRAMPA", ficha.trampas_ia), ("REQUIERE", ficha.conceptos)):
            registrados = {r["to_id"] for r in rels if r["type"] == tipo and r["from_id"] == ficha.id}
            if registrados != set(ids):
                errores.append(f"Grafo: {tipo} no coincide con la ficha")
        for pf in ficha.trampas_ia:
            preguntas = questions_probing(pf, graph_dir, exercise_id=ficha.id)
            if not preguntas:
                errores.append(f"{pf}: sin pregunta disponible")
            for q in preguntas:
                anclas = anchors_for_question(q, graph_dir)
                for ancla in nodos["AnclaRubrica"]:
                    if ancla["pregunta"] == q and (q, ancla["id"]) not in enlaces:
                        errores.append(f"{q}: falta enlace a {ancla['id']}")
                if not anclas or any(set(a) != {0, 1, 2, 3} for a in anclas.values()):
                    errores.append(f"{q}: faltan anclas 0–3")
        if errores:
            return resultado
        referencia = run_tests(ref, exercise_dir, use_docker=use_docker)
        if (referencia.timed_out or not referencia.total
                or referencia.passed != referencia.total
                or any(referencia.by_suite.get(s, (0, 0))[1] == 0 for s in ("public", "hidden"))):
            errores.append("La referencia no pasa todos los tests")
        inicial = run_tests((exercise_dir / ficha.codigo_inicial).read_text(encoding="utf-8"),
                            exercise_dir, use_docker=use_docker)
        if inicial.timed_out or not inicial.total or inicial.passed:
            errores.append("El código inicial debe fallar todos los tests")
        naive = run_tests(ingenua, exercise_dir, use_docker=use_docker)
        publicos = naive.by_suite.get("public", (0, 0))
        if naive.timed_out or not publicos[1] or publicos[0] != publicos[1]:
            errores.append("La ingenua no pasa todos los tests públicos")
        fallidos = {t.removeprefix("hidden::").split("[")[0] for t in naive.failed_tests
                    if t.startswith("hidden::")}
        for pf in ficha.trampas_ia:
            if not fallidos.intersection(ficha.tests_por_trampa[pf]):
                errores.append(f"La ingenua no demuestra la trampa {pf}")
    except (OSError, ValueError, SyntaxError) as exc:
        errores.append(str(exc))
    return resultado


def main() -> None:
    parser = argparse.ArgumentParser(description="Variantes offline de ejercicios")
    sub = parser.add_subparsers(dest="comando", required=True)
    gen = sub.add_parser("generar")
    gen.add_argument("base_id")
    gen.add_argument("--id", required=True, dest="nuevo_id")
    gen.add_argument("--nivel", choices=("bajo", "medio", "alto"), required=True)
    gen.add_argument("--dominio", required=True)
    gen.add_argument("--trampas", required=True)
    gen.add_argument("--modelo")
    gen.add_argument("--confirmo-costo", action="store_true", help="autoriza la llamada paga")
    gen.add_argument("--tope-usd", type=float, default=3.0, help="tope del libro de gasto (E0)")
    gen.add_argument("--libro", type=Path)
    gen.add_argument("--max-tokens", type=int, default=32_000, help="salida máxima de la llamada")
    ver = sub.add_parser("verificar")
    ver.add_argument("exercise_id")
    args = parser.parse_args()
    if args.comando == "verificar":
        r = verificar(EXERCISES_DIR / args.exercise_id, graph_dir=GRAPH_DIR)
        print(json.dumps(r, ensure_ascii=False, indent=2))
        raise SystemExit(1 if r["errores"] else 0)
    trampas = [t.strip() for t in args.trampas.split(",") if t.strip()]
    try:
        base = cargar_banco(EXERCISES_DIR)[args.base_id]
        _destino(base, args.nuevo_id, args.nivel, trampas, EXERCISES_DIR, GRAPH_DIR)
    except (KeyError, ValueError) as exc:
        parser.error(str(exc))
    mensajes = construir_mensajes(EXERCISES_DIR / args.base_id, nivel=args.nivel,
                                  dominio=args.dominio, trampas=trampas, graph_dir=GRAPH_DIR)
    # Estimación orientativa: salida de tamaño similar a la entrada, a 0.1–1 USD/M.
    tokens = 2 * sum(len(m["content"]) for m in mensajes) // 4
    print(f"1 llamada, ~{tokens} tokens (entrada + salida) ≈ USD "
          f"{tokens * 0.1 / 1e6:.3f}–{tokens * 1.0 / 1e6:.3f} "
          "(orientativo a 0.1–1 USD/M; depende del modelo).")
    if not args.confirmo_costo:
        print("No se llamó a la API. Agrega --confirmo-costo para generar.")
        raise SystemExit(2)
    settings = Settings()
    modelo = args.modelo or settings.model_exercise_generator
    if not modelo:
        parser.error("Indica --modelo o MODEL_EXERCISE_GENERATOR")
    from nomos.llm.client import LLMClient

    llm = Presupuesto(LLMClient(settings), tope_usd=args.tope_usd, max_tokens=args.max_tokens,
                      libro=args.libro)
    try:
        d = generar(args.base_id, args.nuevo_id, nivel=args.nivel, dominio=args.dominio,
                    trampas=trampas,
                    llm=llm, model=modelo, exercises_dir=EXERCISES_DIR, graph_dir=GRAPH_DIR)
    except TopeAlcanzado as exc:
        print(f"Cortado sin llamar: {exc}")
        print(llm.resumen())
        raise SystemExit(3) from None
    print(d)
    print(llm.resumen())


if __name__ == "__main__":
    main()
