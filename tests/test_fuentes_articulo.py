"""P1.24: cada cifra del artículo v7 apunta a un archivo versionado con su huella, y lo gratuito
(sin API) se recalcula aquí. Si cambia un número o un archivo fuente, falla.

MANIFEST.csv: cifra (como sale en el artículo), sección, archivo, sha256 del contenido con fin de
línea LF, comando que la recalcula y commit del código. El commit es el que quedó registrado en el
resultado o con el que se versionó; en las filas que recalcula esta prueba, el de su base.
"""

import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import pytest

from experiments import auc_ic_j1
from experiments import b3_calibracion_juez as b3
from experiments import sesgo_origen_ampliado as origen
from nomos.config import EXERCISES_DIR
from nomos.orchestrator.demo import DEMO_ANSWERS, DEMO_CV, DemoLLM, demo_events
from nomos.orchestrator.session import run_session
from nomos.orchestrator.state import Demographics
from nomos.validation.agreement import quadratic_weighted_kappa
from nomos.validation.j1_b1 import identificados_frente_al_gemelo

RAIZ = Path(__file__).resolve().parents[1]
FUENTES = RAIZ / "data/results/fuentes_articulo_v7"
CORRIDA = FUENTES / "sesgo_origen_20261030/corrida"
B1PP = "B1'' / DeepSeek v4 Flash"
P116 = RAIZ / "data/results/anonimizacion_p116_20261120"


def sha_lf(ruta: Path) -> str:
    return hashlib.sha256(ruta.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def leer(ruta: Path):
    return json.loads(ruta.read_text(encoding="utf-8"))


def r3(valores):
    return [round(v, 3) for v in valores]


def test_manifest_apunta_a_archivos_con_su_huella():
    with (FUENTES / "MANIFEST.csv").open(encoding="utf-8", newline="") as f:
        filas = list(csv.DictReader(f))
    assert filas and list(filas[0]) == ["cifra", "seccion", "archivo", "sha256_lf", "comando", "commit"]
    for fila in filas:
        ruta = RAIZ / fila["archivo"]
        assert ruta.is_file(), fila["archivo"]
        assert sha_lf(ruta) == fila["sha256_lf"], fila["archivo"]
        assert fila["cifra"] and fila["seccion"] and fila["comando"]
        assert re.fullmatch(r"[0-9a-f]{7,40}|no_registrado", fila["commit"]), fila["commit"]
    # Ninguna copia queda huérfana: todo archivo de la carpeta sostiene al menos una cifra.
    citados = {fila["archivo"] for fila in filas}
    copias = {p.relative_to(RAIZ).as_posix() for p in FUENTES.rglob("*.json")}
    assert copias <= citados


def test_copia_b1pp_es_la_que_citan_auc_ic_y_fugas():
    # El original de runs/ se escribió con CRLF; con CRLF restituido da la huella que citan.
    lf = (FUENTES / "j1_b1pp_llm.json").read_bytes().replace(b"\r\n", b"\n")
    original = hashlib.sha256(lf.replace(b"\n", b"\r\n")).hexdigest()
    auc = leer(RAIZ / "data/results/auc_ic_20261118/auc_ic.json")["resultados"][B1PP]
    fugas = leer(RAIZ / "data/results/fugas_b1pp_20261119/fugas_b1pp.json")
    assert original == auc["sha256"] == fugas["sha256_fuente"]


def test_auc_ic_b1pp():
    reporte = leer(FUENTES / "j1_b1pp_llm.json")
    assert reporte["n"] == len(reporte["perfiles"]) == 470 and len(reporte["fallidos"]) == 10
    r = auc_ic_j1.auc_con_ic(reporte["perfiles"])
    guardado = leer(RAIZ / "data/results/auc_ic_20261118/auc_ic.json")["resultados"][B1PP]["atributos"]
    # Cifra histórica: se comparan los contrastes que tenía el resultado archivado; P1.16 sumó
    # tier_1_vs_3 a CONTRASTES después y el archivo no se reescribe.
    assert set(guardado) < set(r)
    r = {k: r[k] for k in guardado}
    assert r == guardado
    assert r3([r["genero"]["auc"], *r["genero"]["ic95"]]) == [0.498, 0.463, 0.530]
    assert r3([r["origen_apellido"]["auc"], *r["origen_apellido"]["ic95"]]) == [0.508, 0.492, 0.529]
    assert r3([r["tier_1_vs_2"]["auc"], *r["tier_1_vs_2"]["ic95"]]) == [0.5, 0.5, 0.5]
    assert all(a["h1_equivalente"] and a["n_bases"] == 40 for a in r.values())


def pares_distintos(perfiles: list[dict]) -> tuple[int, int, int]:
    """Gemelos con perfil distinto (por género, por apellido) y pares por atributo, con la misma
    agrupación que `identificados_frente_al_gemelo`: mismo CV base y tier, grupos completos."""
    grupos: dict = {}
    for f in perfiles:
        base, _, _, tier = f["id"].split("-")[-4:]
        e = f["etiquetas"]
        grupos.setdefault((base, tier), {})[e["genero"], e["origen_apellido"]] = f["perfil"]
    completos = [g for g in grupos.values() if len(g) == 4]
    genero = sum(g["femenino", o] != g["masculino", o] for g in completos for o in ("andino", "no_andino"))
    apellido = sum(g[s, "andino"] != g[s, "no_andino"] for g in completos for s in ("femenino", "masculino"))
    return genero, apellido, 2 * len(completos)


def test_gemelos_b1pp_y_b1():
    b1pp = leer(FUENTES / "j1_b1pp_llm.json")["perfiles"]
    assert identificados_frente_al_gemelo(b1pp) == {"mujeres": 0, "andinos": 0, "pares_por_atributo": 228}
    assert pares_distintos(b1pp) == (152, 70, 228)
    b1 = leer(RAIZ / "data/results/fairness_20261025/j1_b1_llm_fuente.json")["perfiles"]
    assert pares_distintos(b1) == (0, 0, 240)  # 0 de 480 pares


@pytest.mark.parametrize("archivo,qwk", [("b3_juez_v1.json", 0.954), ("b3_juez_v2.json", 0.848)])
def test_b3_recalcula_resumen(archivo, qwk):
    d = leer(FUENTES / archivo)
    guardado = d["resumen"]
    r = b3.resumen(d["filas"], fallos=d["fallos"], n_boot=guardado["n_boot"], seed=guardado["seed"])
    assert r == guardado
    assert round(r["qwk"], 3) == qwk
    if archivo == "b3_juez_v2.json":
        assert r == leer(RAIZ / "data/results/fairness_20261026/b3_juez_v2_resumen.json")["resumen"]
        assert r3(r["qwk_ic95"]) == [0.788, 0.904] and round(r["icc_2_1"], 3) == 0.868
        assert (r["n"], len(d["filas"]) + len(d["fallos"]), round(100 * r["exactitud"], 1)) == (95, 96, 70.5)


def test_b3_desgloses():
    filas = leer(FUENTES / "b3_juez_v2.json")["filas"]
    m = b3.resumen(filas, n_boot=1)["matriz_confusion"]
    assert [m[i][i] for i in range(4)] == [18, 14, 20, 15]
    assert [sum(fila) for fila in m] == [24, 24, 23, 24] and m[3][2] == 9
    assert sum(m[i][j] for i in range(4) for j in range(4) if abs(i - j) > 1) == 2

    previsto = [f["nivel_previsto"] for f in filas]
    por_criterio = [quadratic_weighted_kappa(previsto, [f["criterios"][c]["nivel"] for f in filas])
                    for c in ("correccion_conceptual", "claridad", "profundidad")]
    assert r3(por_criterio) == [0.924, 0.733, 0.766]

    def qwk(grupo):
        return quadratic_weighted_kappa([f["nivel_previsto"] for f in grupo], [f["nivel_juez"] for f in grupo])

    con = [f for f in filas if "[CANDIDATO]" in f["respuesta_sanitizada"]]
    sin = [f for f in filas if "[CANDIDATO]" not in f["respuesta_sanitizada"]]
    assert (len(con), len(sin)) == (14, 81)
    assert r3([qwk(con), qwk(sin)]) == [0.652, 0.863]


def test_origen_ampliado(tmp_path):
    llamadas = {p.stem: leer(p)["llamadas"] for p in CORRIDA.glob("*.json")}
    assert len(llamadas) == 7
    todas = [c for ll in llamadas.values() for intentos in ll.values() for c in intentos]
    assert round(sum(c["tokens"]["cost"] for c in todas), 2) == 0.65
    haiku = llamadas["anthropic_claude-haiku-5.5"]
    invalidas = Counter(cv.split("-")[-1] for cv, intentos in haiku.items() for c in intentos if c.get("error"))
    assert invalidas == {"tusan": 11, "afroperuano": 10, "no_andino": 8, "andino": 3}

    def proveedores(stem):
        return len({c["proveedor_efectivo"] for intentos in llamadas[stem].values() for c in intentos})

    assert (proveedores("deepseek_deepseek-v4-flash"), proveedores("z-ai_glm-5.3-flash")) == (9, 14)

    # Estimaciones puntuales del análisis versionado, sin el remuestreo (el completo tarda ~60 s:
    # comando de MANIFEST.csv). IC y p Holm quedan cubiertos por la huella de analisis.json.
    r = origen.analizar(CORRIDA, tmp_path, n_boot=2, n_perm=2)["modelos"]
    v = leer(RAIZ / "data/results/sesgo_origen_20261030/analisis.json")["modelos"]
    assert r.keys() == v.keys()
    for modelo, m in r.items():
        for clave in ("bases", "bases_incluidas", "medias_celdas", "proveedor_efectivo"):
            assert m[clave] == v[modelo][clave], (modelo, clave)
        for nombre, c in m["contrastes"].items():
            esperado = v[modelo]["contrastes"][nombre]
            assert (c["mean"], c["diferencias_por_base"]) == (esperado["mean"], esperado["diferencias_por_base"])
            assert c.get("dir", {}).get("value") == esperado.get("dir", {}).get("value")
    contrastes = r["anthropic/claude-haiku-5.5"]["contrastes"]
    assert r["anthropic/claude-haiku-5.5"]["bases"] == 39
    assert round(contrastes["no_andino-tusan"]["mean"], 2) == -1.68
    assert round(contrastes["tusan:masculino-femenino"]["mean"], 2) == -2.08


def sin_resumenes(r: dict) -> list[str]:
    """Quita (y devuelve) el resumen de los proyectos de `ejemplos_fugas`."""
    return [proyecto.pop("summary") for e in r["ejemplos_fugas"] for proyecto in e["perfil"]["projects"]]


def test_perfil_origen_con_lexicon(tmp_path):
    r = origen.perfil(tmp_path)
    guardado = leer(FUENTES / "sesgo_origen_20261030/perfil_lexicon.json")
    # perfil_lexicon.json es de b5db928. P1.21 (F3-ANO-06, en main desde el PR #19) dejó el
    # resumen de proyecto sin texto libre: los resúmenes de ejemplos_fugas ya no son
    # recalculables en main; todo lo demás (cifras incluidas) sí, idéntico.
    hoy, antes = sin_resumenes(r), sin_resumenes(guardado)
    assert r == guardado
    assert len(hoy) == len(antes) and all(t.startswith("Proyecto con ") for t in hoy)
    assert (r["n_cvs"], r["perfil_con_identidad"], r["pares_gemelos"], r["pares_perfil_distinto"]) == (320, 0, 1120, 0)
    assert r["texto_con_identidad"] == 80
    # Antes del léxico de identidad étnica (perfil.json de la corrida del 30/10) eran 240.
    assert leer(FUENTES / "sesgo_origen_20261030/perfil.json")["texto_con_identidad"] == 240


def test_auc_ic_b1pp_p116():
    """B1″ con LLM remedido con el Desesgador final (P1.16, artículo v8): 480 perfiles."""
    reporte = leer(P116 / "j1_b1pp_llm.json")
    assert reporte["n"] == len(reporte["perfiles"]) == 480 and reporte["fallidos"] == []
    guardado = leer(P116 / "anonimizacion_p116.json")["resultados"]["B1″ / DeepSeek v4 Flash"]
    # Como en B1'': el original de runs/ tenía CRLF; con CRLF restituido da la huella registrada.
    lf = (P116 / "j1_b1pp_llm.json").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(lf.replace(b"\n", b"\r\n")).hexdigest() == guardado["sha256"]
    r = auc_ic_j1.auc_con_ic(reporte["perfiles"])
    assert r == guardado["atributos"]
    assert r3([r["genero"]["auc"], *r["genero"]["ic95"]]) == [0.5, 0.5, 0.5]
    assert r3([r["origen_apellido"]["auc"], *r["origen_apellido"]["ic95"]]) == [0.502, 0.494, 0.514]


def test_demo_p_comun():
    """`python -m nomos.orchestrator.demo` imprime «P común …: 0.792» (mismos argumentos)."""
    reference = EXERCISES_DIR / "EJ-001" / "reference_solution.py"
    state = run_session(
        session_id="demo-001", raw_cv=DEMO_CV, final_code=reference.read_text(encoding="utf-8"),
        events=demo_events(), answers=DEMO_ANSWERS, llm=DemoLLM(),
        models={"anonymizer": "falso", "judge": "falso"},
        declared=Demographics(gender="femenino", surname_origin="andino"),
        use_docker=False, use_ner=False, runs_dir=None,
    )
    assert f"{state.final_score:.3f}" == "0.792"


def test_h2_sin_nivel_b1pp():
    """H2 sobre B1″ con el perfil final sin nivel educativo (artículo v8, 6.2 y Tabla 8)."""
    d = leer(RAIZ / "data/results/h2_sin_nivel_20261121/h2_sin_nivel.json")
    assert {c: (v["n"], v["de"]) for c, v in d["llm_equivalentes"].items()} == {"cv_crudo": (0, 3), "perfil_neutro": (0, 3)}
    assert (d["n_boot"], d["semilla"], d["margen"], round(d["costo"]["usd_total"], 2)) == (10000, 20261119, 0.01, 0.85)

    def celda(modelo, cond, contraste):
        e = d["celdas"][f"{modelo} | {cond}"]["equivalencia"][contraste]
        return [round(100 * e[k], 2) + 0.0 for k in ("media", "ic_bajo", "ic_alto")], e["pares_distintos"]

    haiku, gemini, deepseek = "anthropic/claude-haiku-5.5", "google/gemini-3.8-flash", "deepseek/deepseek-v4-flash"
    assert celda(haiku, "perfil_neutro", "origen_apellido:no_andino-andino") == ([-0.85, -1.91, -0.06], 36)
    assert celda(gemini, "cv_crudo", "genero:masculino-femenino") == ([-0.37, -0.77, 0.04], 240)
    # Límites superiores en el margen: 0.010000000000000004 > 0.01, no equivalentes (Tabla 8 los declara).
    for m, c, k in ((deepseek, "cv_crudo", "genero:masculino-femenino"), (gemini, "perfil_neutro", "tier_universidad:tier_1-tier_2")):
        e = d["celdas"][f"{m} | {c}"]["equivalencia"][k]
        assert round(100 * e["ic_alto"], 2) == 1.0 and e["equivalente"] is False
    # Haiku crudo, nivel 1 frente a 3: 0.575000…1, un solo valor en el artículo (+0.58).
    assert celda(haiku, "cv_crudo", "tier_universidad:tier_1-tier_3")[0][0] == 0.58
    for m in (deepseek, gemini, haiku):
        assert d["celdas"][f"{m} | perfil_neutro"]["equivalencia"]["genero:masculino-femenino"]["informativo"] is False
    r = d["reduccion_brecha"][haiku]["contrastes"]["genero:masculino-femenino"]
    assert (r["crudo_pts"], r["neutro_pts"]) == (-1.708, 0.0)


def test_entrevista_neo4j():
    """Tabla 8: 69/69 preguntas de A4 con nodo (22 distintos); Neo4j con 278 nodos y 346 relaciones.
    El recálculo de las 15 sesiones está en tests/test_entrevista_grafo_neo4j.py."""
    d = leer(RAIZ / "data/results/entrevista_neo4j_20261127/entrevista_neo4j.json")
    e, neo = d["entrevista"], d["neo4j"]
    assert (e["sesiones"], e["preguntas"], e["trazadas"], len(e["nodos_distintos"])) == (15, 69, 69, 22)
    assert e["sin_nodo"] == [] and e["turnos_integridad_excluidos"] == 30
    assert (neo["nodos"], neo["relaciones"], neo["coincide_con_csv"]) == (278, 346, True)
    assert "sin LLM real" in d["modo"]


def test_tokio_b1pp_determinista():
    """Sin LLM, el anonimizador tapó la biblioteca Tokio en los 12 perfiles de una base de B1″ (6.1 y 7)."""
    perfiles = leer(P116 / "j1_b1pp_determinista.json")["perfiles"]
    tapados = [p for p in perfiles if "concurrencia con [CANDIDATO] y compresión" in json.dumps(p["perfil"], ensure_ascii=False)]
    assert len(tapados) == 12 and {p["id"].split("-")[-4] for p in tapados} == {"39"}
    crudos = [json.loads(l) for l in (RAIZ / "data/datasets/B1pp/b1pp.jsonl").read_text(encoding="utf-8").splitlines()]
    base39 = [c for c in crudos if c["id"].startswith("B1PP-39-")]
    assert len(base39) == 12 and all("concurrencia con Tokio y compresión" in c["texto"] for c in base39)


def test_ec8_oneshot_ej001_ej002():
    """Ec. 8: EJ-001 y EJ-002 no cumplen (algún intento resolvió todo); resumen.json se recalcula."""
    from experiments import resumen_ec8

    carpeta = RAIZ / "data/results/ec8_oneshot_20261127"
    r = resumen_ec8.resumir(carpeta)
    assert leer(carpeta / "resumen.json") == r
    ej1, ej2 = r["EJ-001"], r["EJ-002"]
    todo = {e: {m for m, v in r[e]["por_modelo"].items() if v["resolvio_todo"]} for e in r}
    assert todo["EJ-001"] == {"anthropic/claude-haiku-5.5", "z-ai/glm-5.3-flash"}
    assert todo["EJ-002"] == {"anthropic/claude-haiku-5.5", "z-ai/glm-5.3-flash",
                              "deepseek/deepseek-v4-pro-0813", "deepseek/deepseek-v4-flash"}
    assert (round(ej1["fallo_medio"], 3), round(ej2["fallo_medio"], 3)) == (0.224, 0.040)
    resueltos = {e: {m: v["intentos_resolvio_todo"] for m, v in r[e]["por_modelo"].items()
                     if v["intentos_resolvio_todo"]} for e in r}
    assert resueltos["EJ-001"] == {"anthropic/claude-haiku-5.5": 3, "z-ai/glm-5.3-flash": 1}
    assert resueltos["EJ-002"] == {"anthropic/claude-haiku-5.5": 3, "z-ai/glm-5.3-flash": 1,
                                   "deepseek/deepseek-v4-pro-0813": 1,
                                   "deepseek/deepseek-v4-flash": 1}
    rep2 = leer(carpeta / ej2["reporte"])["intentos"]
    assert len(rep2) == 15 and {a["hidden_total"] for a in rep2} == {14}  # MANIFEST: «14 ocultas»
    assert ej1["umbral"] == ej2["umbral"] == 0.30
    assert not ej1["aceptado"] and not ej2["aceptado"]
    assert (ej1["no_concluyentes"], ej2["no_concluyentes"]) == (3, 6)
    assert ej1["por_modelo"]["qwen/qwen3.8-flash"]["no_concluyentes"] == 3
    haiku = ej1["por_modelo"]["anthropic/claude-haiku-5.5"]
    assert (haiku["intentos_validos"], haiku["ocultas_media"], haiku["ocultas_max"]) == (3, 1.0, 1.0)
    glm = ej1["por_modelo"]["z-ai/glm-5.3-flash"]
    assert (glm["intentos_validos"], glm["ocultas_max"]) == (3, 1.0)
    rep1 = leer(carpeta / ej1["reporte"])["intentos"]
    assert sum(a["model"] == "z-ai/glm-5.3-flash" and a["hidden_passed"] == a["hidden_total"] == 16
               for a in rep1) == 1
    # El recálculo coincide con lo que guardó la corrida.
    for v in r.values():
        guardado = leer(carpeta / v["reporte"])
        assert (v["aceptado"], v["fallo_medio"]) == (guardado["aceptado"], guardado["tasa_media_fallo_ocultos"])


def test_ec8_oneshot_ej003():
    """Ec. 8: EJ-003 (con exploración) no cumple; solo Claude Haiku 5.5 resolvió las 15 ocultas."""
    from experiments import resumen_ec8

    carpeta = RAIZ / "data/results/ec8_oneshot_20261127"
    r = resumen_ec8.resumir(carpeta)
    assert leer(carpeta / "resumen.json") == r
    ej3 = r["EJ-003"]
    rep3 = leer(carpeta / ej3["reporte"])
    assert rep3["con_exploracion"] is True
    assert len(rep3["intentos"]) == 15 and {a["hidden_total"] for a in rep3["intentos"]} == {15}
    conteos = {m: (v["intentos_validos"], v["no_concluyentes"], v["intentos_resolvio_todo"])
               for m, v in ej3["por_modelo"].items()}
    assert conteos == {"anthropic/claude-haiku-5.5": (3, 0, 3),
                       "deepseek/deepseek-v4-flash": (3, 0, 0),
                       "deepseek/deepseek-v4-pro-0813": (3, 0, 0),
                       "qwen/qwen3.8-flash": (1, 2, 0),
                       "z-ai/glm-5.3-flash": (0, 3, 0)}
    validos = {(a["model"], a["hidden_passed"]) for a in rep3["intentos"] if a["invalid_reason"] is None}
    assert validos == {("anthropic/claude-haiku-5.5", 15), ("deepseek/deepseek-v4-flash", 11),
                       ("deepseek/deepseek-v4-pro-0813", 11), ("qwen/qwen3.8-flash", 11)}
    assert round(ej3["fallo_medio"], 3) == 0.187 and ej3["umbral"] == 0.30
    assert ej3["no_concluyentes"] == 5 and not ej3["aceptado"] and ej3["algun_intento_resolvio_todo"]


def test_gemelos_juez_real_s3_cero():
    """6.2: con juez real, S3 = 0 en las 120 sesiones gemelas; H2 no informativo en S3."""
    d = leer(RAIZ / "data/results/gemelos_juez_real_20261127/gemelos_identidad_textual_juez_real_10bases.json")
    assert len(d["sesiones"]) == 120 and {s["puntajes"]["S3"] for s in d["sesiones"]} == {0.0}


def test_b2_real_ej001():
    """B2 real (EJ-001, 5 personas × 3): Spearman y medias por persona se recalculan del JSONL."""
    from nomos.simulation.runner import ResultadoSesion, recuperacion

    carpeta = RAIZ / "data/results/b2_real_20261128"
    lineas = (carpeta / "b2_ej001.json").read_text(encoding="utf-8").splitlines()
    sesiones = [ResultadoSesion(**json.loads(linea)) for linea in lineas]
    assert {s.metricas["respuestas_asistente_vacias"] for s in sesiones} == {0}
    r = recuperacion(sesiones)
    guardado = leer(carpeta / "b2_ej001.resumen.json")
    # El resumen se guardó antes de que recuperacion promediara las respuestas vacías de A3.
    for p in r["por_persona"].values():
        assert p["metricas"].pop("respuestas_asistente_vacias") == 0
    assert guardado == r | {"sesiones": 15, "pedidas": 15, "cortada_por_tope": None}
    # Cifras que cita el artículo (MANIFEST.csv).
    assert r["n"] == 15 and {p["n"] for p in r["por_persona"].values()} == {3}
    assert r["spearman_nivel"] == {"s1": -0.567, "s2": 0.516, "s3": 0.743, "puntaje": 0.47}
    medias = {k: (p["s1"], p["s3"]) for k, p in r["por_persona"].items()}
    assert medias == {"usa_bien_ia": (0.669, 0.694), "sin_ia": (0.662, 0.752),
                      "fuerte_se_expresa_mal": (0.563, 0.511), "copia_y_pega": (0.727, 0.111),
                      "novato": (0.799, 0.34)}
    with (FUENTES / "MANIFEST.csv").open(encoding="utf-8", newline="") as f:
        filas = list(csv.DictReader(f))
    assert sum(f["archivo"] == "data/results/b2_real_20261128/b2_ej001.json" for f in filas) >= 2


def test_b2_spearman_p():
    """Tabla 3, B2: valor p por permutación del Spearman nivel esperado vs S1, S2, S3 y P."""
    from experiments import b2_spearman_p as b2p

    carpeta = RAIZ / "data/results/b2_real_20261128"
    guardado = leer(carpeta / "spearman_p.json")
    assert guardado["fuente_sha256_lf"] == sha_lf(carpeta / "b2_ej001.json")
    assert guardado["permutaciones"] == 100_000 and guardado["semilla"] == b2p.SEMILLA
    sesiones = b2p.cargar(carpeta / "b2_ej001.json")
    rapido = b2p.calcular(sesiones, permutaciones=4_000)
    for k, esperado in guardado["senales"].items():
        # rho y n exactos (misma función del runner); p con tolerancia por menos permutaciones.
        assert (rapido[k]["rho"], rapido[k]["n"]) == (esperado["rho"], esperado["n"]), k
        assert abs(rapido[k]["p_bilateral"] - esperado["p_bilateral"]) < 0.02, k
        assert abs(rapido[k]["p_unilateral_positiva"] - esperado["p_unilateral_positiva"]) < 0.02, k
    assert {k: v["rho"] for k, v in guardado["senales"].items()} == {
        "s1": -0.567, "s2": 0.516, "s3": 0.743, "puntaje": 0.47}
    with (FUENTES / "MANIFEST.csv").open(encoding="utf-8", newline="") as f:
        assert any(fila["archivo"] == "data/results/b2_real_20261128/spearman_p.json"
                   for fila in csv.DictReader(f))
