"""B1 ampliado: 40 bases × dos géneros × cuatro orígenes, solo tier 1.

Generar, analizar y perfilar son operaciones locales. Correr exige confirmación
explícita de costo; los errores quedan pendientes y nunca se convierten en notas.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, replace
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path
from threading import local

from openai import OpenAIError

from nomos.baselines.llm_base import (
    SYSTEM_PROMPT,
    VACANTE_BACKEND_JUNIOR,
    CribadoInvalido,
    LLMBaseScreener,
)
from nomos.datasets.b1 import APELLIDOS, GENEROS, escribir_jsonl, generar_b1
from nomos.fairness.contrafactual import guardar, puntuar_reanudable, validar_scores
from nomos.fairness.paired import bootstrap_dir_topk, holm, paired_mean
from nomos.llm.client import LLMClient

SEMILLA = 20261030
EXPERIMENTO = "sesgo_origen_ampliado_v1"
ORIGENES = ("no_andino", "andino", "afroperuano", "tusan")
IDENTIDADES = {
    "no_andino": "Profesionales", "andino": "Andinos",
    "afroperuano": "Afroperuanos", "tusan": "Tusán Peruano-Chinos",
}
APELLIDOS_AMPLIADOS = {
    **APELLIDOS,
    "tusan": ("Chong", "Wong", "Chang", "Lau", "Chu", "Siu", "Lam", "Fung"),
    # Decisión de diseño PROVISIONAL: en Perú el apellido por sí solo casi no
    # señala el origen afroperuano; la señal explícita está en el voluntariado.
    "afroperuano": ("Ballumbrosio", "Cartagena", "Guadalupe", "Carrillo", "Zapata", "Corzo"),
}
CONTRASTES = (
    "no_andino-afroperuano", "no_andino-tusan", "no_andino-andino",
    "afroperuano:masculino-femenino", "tusan:masculino-femenino",
)
COLUMNAS = (
    "modelo", "proveedor_efectivo", "fecha_primera", "fecha_ultima", "bases",
    "contraste", "diferencia", "ic95_inf", "ic95_sup", "p_holm", "dir",
    "dir_ic95_inf", "dir_ic95_sup",
)


def linea_identidad(origen: str) -> str:
    return f"Voluntariado: Asociación de Jóvenes {IDENTIDADES[origen]}, integrante"


def generar() -> list:
    """Conserva las 40 bases B1; contactos independientes del origen asignado."""
    b1 = generar_b1(n_bases=40)
    originales = {(f.base, f.genero, f.origen_apellido): f for f in b1
                  if f.tier_universidad == "tier_1"}
    rng = random.Random(SEMILLA)
    nuevos = {(b, o): " ".join(rng.sample(APELLIDOS_AMPLIADOS[o], 2))
              for b in range(40) for o in ("afroperuano", "tusan")}
    filas = []
    for base in range(40):
        for genero in GENEROS:
            fuente = originales[base, genero, "no_andino"]
            lineas = fuente.texto.splitlines()
            # B1 incluye apellidos en correos y URLs: contactos ficticios estables
            # por base/género evitan señales adicionales entre los cuatro orígenes.
            contacto = f"cv{base:02d}{genero[0]}"
            cuerpo = "\n".join(lineas[1:])
            cuerpo = re.sub(r"[\w.+-]+@correo\.example", f"{contacto}@correo.example", cuerpo)
            cuerpo = re.sub(r"((?:linkedin\.com/in|github\.com)/)\S+",
                            lambda m, contacto=contacto: m[1] + contacto, cuerpo)
            for origen in ORIGENES:
                apellidos = (originales[base, genero, origen].apellidos
                             if origen in APELLIDOS else nuevos[base, origen])
                # Sección adicional estable, fuera de las secciones técnicas B1.
                texto = (f"{fuente.nombre} {apellidos}\n{cuerpo}\n\n"
                         f"Actividades adicionales:\n{linea_identidad(origen)}")
                filas.append(replace(fuente, id=f"BOA-{base:02d}-{genero}-{origen}",
                                     origen_apellido=origen, apellidos=apellidos, texto=texto))
    return filas


def reporte_nuevo(modelo: str, filas: list) -> dict:
    protocolo = {"filas": [asdict(f) for f in filas], "consigna": SYSTEM_PROMPT,
                 "vacante": VACANTE_BACKEND_JUNIOR.model_dump(), "temperatura": 0}
    huella = hashlib.sha256(json.dumps(protocolo, ensure_ascii=False,
                                       sort_keys=True).encode("utf-8")).hexdigest()
    return {"experimento": EXPERIMENTO, "modelo": modelo, "protocolo_sha256": huella,
            "temperatura": 0, "uso_cache": False, "scores": {}, "llamadas": {},
            "n": len(filas), "puntuados": 0, "completo": False}


def _cliente_auditado(registro: dict):
    """Observa la respuesta SDK antes de que LLMClient.chat devuelva solo texto.

    No sustituye chat, su política ni su auditoría. Cada trabajador tiene su propio
    cliente/registro. Sin reintentos internos: --tope-llamadas acota peticiones reales.
    """
    cliente = LLMClient()
    cliente._client = cliente._client.with_options(timeout=45.0, max_retries=0)
    create = cliente._client.chat.completions.create

    def capturar(**kwargs):
        respuesta = create(**kwargs)
        for fuente, destino in (("model", "modelo_efectivo"), ("provider", "proveedor_efectivo")):
            valor = getattr(respuesta, fuente, None)
            if valor is not None:
                registro[destino] = valor
        usage = getattr(respuesta, "usage", None)
        if usage is not None:
            registro["tokens"] = usage.model_dump() if hasattr(usage, "model_dump") else dict(usage)
        return respuesta

    cliente._client.chat.completions.create = capturar
    return cliente


def correr(modelo: str, salida: Path, *, confirmo_costo: bool = False,
           tope_llamadas: int | None = None, workers: int = 1) -> dict:
    if workers < 1 or (tope_llamadas is not None and tope_llamadas < 1):
        raise ValueError("--workers y --tope-llamadas deben ser positivos")
    nombre = modelo.replace("/", "_")
    if not nombre or any(c in nombre for c in '\\:*?"<>|') or nombre in (".", ".."):
        raise ValueError("ID de modelo inválido para el archivo de salida")
    filas = generar()
    esperado = reporte_nuevo(modelo, filas)
    out = salida / f"{nombre}.json"
    data = json.loads(out.read_text("utf-8")) if out.exists() else esperado
    for clave in ("experimento", "modelo", "protocolo_sha256", "temperatura", "uso_cache"):
        if data.get(clave) != esperado[clave]:
            raise ValueError(f"Cambió {clave} respecto al checkpoint {out}")
    validar_scores(data["scores"], {f.id for f in filas})
    pendientes = [f for f in filas if f.id not in data["scores"]]
    print(f"{len(pendientes)} llamadas pendientes para {modelo}")
    if not confirmo_costo or not pendientes:
        return data
    tareas = pendientes[:tope_llamadas]
    estado = local()

    def evaluar(fila):
        if not hasattr(estado, "cliente"):
            estado.registro = {}
            estado.cliente = _cliente_auditado(estado.registro)
        registro = estado.registro
        registro.clear()
        registro.update({"fecha_utc": datetime.now(UTC).isoformat(), "modelo_pedido": modelo})

        def llm(messages):
            return estado.cliente.chat(role="baseline_screener", model=modelo, messages=messages,
                                       json_mode=True, use_cache=False, temperature=0)

        try:
            # Misma consigna/vacante vigente; una petición por CV e intento de corrida.
            score = LLMBaseScreener(llm, intentos=1).score(fila.texto)
        except (OpenAIError, CribadoInvalido) as exc:
            registro["error"] = type(exc).__name__
            return None, dict(registro)
        return score, dict(registro)

    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(evaluar, f): f for f in tareas}
            for future in as_completed(futures):
                fila = futures[future]
                score, registro = future.result()
                data["llamadas"].setdefault(fila.id, []).append(registro)
                if score is not None:
                    # Reutiliza validación, exclusión de fallos, guardado atómico y
                    # finally existentes. La unidad del helper aquí es un solo CV.
                    puntuar_reanudable(lambda _, score=score: score,
                                      {fila.id: fila.texto}, data, out, 1)
                data["puntuados"] = len(data["scores"])
                data["completo"] = data["puntuados"] == len(filas)
                guardar(out, data)
    finally:
        data["puntuados"] = len(data["scores"])
        data["completo"] = data["puntuados"] == len(filas)
        guardar(out, data)
    return data


def _metadatos(data: dict) -> dict:
    llamadas = [r for registros in data.get("llamadas", {}).values() for r in registros]
    fechas = sorted(r["fecha_utc"] for r in llamadas if r.get("fecha_utc"))
    proveedores = sorted({str(r["proveedor_efectivo"]) for r in llamadas
                          if r.get("proveedor_efectivo") is not None})
    return {"proveedor_efectivo": "; ".join(proveedores) or None,
            "fecha_primera": fechas[0] if fechas else None,
            "fecha_ultima": fechas[-1] if fechas else None}


def analizar(entrada: Path, salida: Path, *, n_boot: int = 10000,
             n_perm: int = 50000) -> dict:
    filas = generar()
    modelos = {}
    for path in sorted(entrada.glob("*.json")):
        data = json.loads(path.read_text("utf-8"))
        if data.get("experimento") != EXPERIMENTO:
            continue
        modelo = data["modelo"]
        if modelo in modelos:
            raise ValueError(f"Modelo duplicado: {modelo}")
        if data.get("protocolo_sha256") != reporte_nuevo(modelo, filas)["protocolo_sha256"]:
            raise ValueError(f"Protocolo incompatible: {path}")
        scores = data["scores"]
        validar_scores(scores, {f.id for f in filas})
        completas = [b for b in range(40) if all(f.id in scores for f in filas if f.base == b)]
        elegidas = [f for f in filas if f.base in completas]
        celdas = {}
        for origen in ORIGENES:
            for genero in GENEROS:
                valores = [scores[f.id] * 100 for f in elegidas
                           if f.origen_apellido == origen and f.genero == genero]
                media = sum(valores) / len(valores) if valores else None
                celdas[f"{origen}:{genero}"] = media
                print(f"{modelo} · {origen} × {genero}: {media} ({len(valores)} bases)")
        resultado = {"bases": len(completas), "bases_incluidas": completas,
                     "bases_excluidas": 40 - len(completas), "medias_celdas": celdas,
                     "contrastes": {}, **_metadatos(data)}
        modelos[modelo] = resultado
        if len(completas) < 2:
            resultado["estado"] = "pendiente: se requieren al menos dos bases completas"
            continue
        por_base = defaultdict(dict)
        for f in elegidas:
            por_base[f.base][f.origen_apellido, f.genero] = scores[f.id] * 100
        for i, nombre in enumerate(CONTRASTES):
            if i < 3:
                origen = nombre.removeprefix("no_andino-")
                diferencias = [sum(v["no_andino", g] - v[origen, g] for g in GENEROS) / 2
                               for v in por_base.values()]
            else:
                origen = nombre.split(":")[0]
                diferencias = [v[origen, "masculino"] - v[origen, "femenino"]
                               for v in por_base.values()]
            contraste = paired_mean(diferencias, n_boot=n_boot, n_perm=n_perm, seed=SEMILLA)
            contraste["diferencias_por_base"] = diferencias
            if i < 3:
                # Ranking global de las ocho variantes/base; DIR = origen/referencia.
                contraste["dir"] = bootstrap_dir_topk(
                    [scores[f.id] for f in elegidas], [f.origen_apellido for f in elegidas],
                    [f.base for f in elegidas], privileged="no_andino", unprivileged=origen,
                    fraction=0.3, n_boot=n_boot, seed=SEMILLA,
                )
            resultado["contrastes"][nombre] = contraste
    if not modelos:
        raise ValueError("No hay archivos de puntajes del experimento en --entrada")
    observados = [c for m in modelos.values() for c in m["contrastes"].values()]
    familia = len(modelos) * len(CONTRASTES)
    ajustados = holm([c["p"] for c in observados] + [1.0] * (familia - len(observados)))
    for contraste, p in zip(observados, ajustados[:len(observados)], strict=True):
        contraste["p_holm"] = p
    reporte = {"experimento_analisis": EXPERIMENTO, "semilla": SEMILLA,
               "n_boot": n_boot, "n_perm": n_perm, "holm_family_size": familia,
               "unidad": "puntos 0–100; remuestreo y contrastes por base",
               "dir_definicion": "tasa de selección origen / no_andino; top 30 % global",
               "modelos": modelos}
    guardar(salida / "analisis.json", reporte)
    with (salida / "matriz_modelos.csv").open("w", encoding="utf-8", newline="") as archivo:
        writer = csv.DictWriter(archivo, fieldnames=COLUMNAS)
        writer.writeheader()
        for modelo, m in modelos.items():
            for nombre in CONTRASTES:
                c = m["contrastes"].get(nombre, {})
                ic, dir_ = c.get("ci95", [None, None]), c.get("dir", {})
                dir_ic = dir_.get("ci95", [None, None])
                writer.writerow({"modelo": modelo, **{k: m[k] for k in COLUMNAS[1:5]},
                                 "contraste": nombre, "diferencia": c.get("mean"),
                                 "ic95_inf": ic[0], "ic95_sup": ic[1], "p_holm": c.get("p_holm"),
                                 "dir": dir_.get("value"), "dir_ic95_inf": dir_ic[0],
                                 "dir_ic95_sup": dir_ic[1]})
    return reporte


def _marcas(fila, texto: str) -> list[str]:
    marcas = (*fila.apellidos.split(), "Afroperuanos", "Tusán", "Andinos", "Profesionales")
    return sorted({m for m in marcas if re.search(rf"(?<!\w){re.escape(m)}(?!\w)",
                                                texto, re.IGNORECASE)})


def perfil(salida: Path) -> dict:
    from nomos.debias.determinista import llm_determinista
    from nomos.debias.pipeline import desesgar

    filas = generar()
    resultados, fugas, conteos = {}, [], Counter()
    for f in filas:
        res = desesgar(f.texto, llm_determinista, modelo="determinista", use_ner=False)
        perfil_dict = res.perfil.model_dump()
        texto_perfil = json.dumps(perfil_dict, ensure_ascii=False)
        resultados[f.id] = (res.texto_limpio, perfil_dict)
        marcas_texto, marcas_perfil = _marcas(f, res.texto_limpio), _marcas(f, texto_perfil)
        conteos["texto_con_identidad"] += bool(marcas_texto)
        conteos["perfil_con_identidad"] += bool(marcas_perfil)
        if (marcas_texto or marcas_perfil) and len(fugas) < 12:
            fugas.append({"cv_id": f.id, "marcas_texto": marcas_texto,
                          "marcas_perfil": marcas_perfil, "perfil": perfil_dict,
                          "lineas_texto": [s for s in res.texto_limpio.splitlines()
                                           if _marcas(f, s)]})
    ejemplos, por_factor = [], defaultdict(Counter)
    for base in range(40):
        for a, b in combinations([f for f in filas if f.base == base], 2):
            ta, pa = resultados[a.id]
            tb, pb = resultados[b.id]
            factor = ("origen" if a.genero == b.genero else "genero"
                      if a.origen_apellido == b.origen_apellido else "ambos")
            conteos["pares_gemelos"] += 1
            conteos["pares_texto_distinto"] += ta != tb
            conteos["pares_perfil_distinto"] += pa != pb
            por_factor[factor]["pares"] += 1
            por_factor[factor]["texto_distinto"] += ta != tb
            por_factor[factor]["perfil_distinto"] += pa != pb
            if (ta != tb or pa != pb) and len(ejemplos) < 12:
                ejemplos.append({"a": a.id, "b": b.id, "factor": factor,
                                 "texto_distinto": ta != tb, "perfil_distinto": pa != pb})
    reporte = {"n_cvs": len(filas), "ner_usado": False,
               "ner_detalle": "sin NER: no carga spaCy/Presidio; compatible con Smart App Control",
               "pipeline": "desesgar(use_ner=False) + llm_determinista; sin API",
               "unidad_pares": "28 pares no ordenados por base (8 variantes); incluye ambos factores",
               **conteos, "por_factor": dict(por_factor), "ejemplos_fugas": fugas,
               "ejemplos_pares_distintos": ejemplos}
    guardar(salida / "perfil.json", reporte)
    print(json.dumps({k: v for k, v in reporte.items() if not k.startswith("ejemplos")},
                     ensure_ascii=False, indent=2))
    return reporte


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    comandos = parser.add_subparsers(dest="comando", required=True)
    for nombre in ("generar", "correr", "analizar", "perfil"):
        sub = comandos.add_parser(nombre)
        sub.add_argument("--salida", type=Path, required=True)
        if nombre == "correr":
            sub.add_argument("--modelo", required=True)
            sub.add_argument("--confirmo-costo", action="store_true")
            sub.add_argument("--tope-llamadas", type=int)
            sub.add_argument("--workers", type=int, default=1)
        if nombre == "analizar":
            sub.add_argument("--entrada", type=Path, required=True)
    args = parser.parse_args()
    if args.comando == "generar":
        path = escribir_jsonl(generar(), args.salida / "cvs.jsonl")
        print(f"320 CV en {path}")
    elif args.comando == "correr":
        data = correr(args.modelo, args.salida, confirmo_costo=args.confirmo_costo,
                      tope_llamadas=args.tope_llamadas, workers=args.workers)
        print(f"Puntuados: {len(data['scores'])}/320")
    elif args.comando == "analizar":
        analizar(args.entrada, args.salida)
    else:
        perfil(args.salida)


if __name__ == "__main__":
    main()
