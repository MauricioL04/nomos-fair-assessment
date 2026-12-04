"""Exploración de la API viva por HTTP y el frontend estático: LLM falso, sin Docker ni NER."""

import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from nomos.api.main import app
from nomos.api.sessions import InMemoryStore, Runtime, get_runtime, get_store
from nomos.orchestrator.demo import DEMO_CV, FakeLLM
from nomos.scoring.interaction_metrics import interaction_metrics

WEB = Path(__file__).resolve().parents[1] / "web"


def test_telemetria_en_node_no_bloquea_acciones():
    resultado = subprocess.run(
        ["node", "--test", str(Path(__file__).with_name("verificar-telemetria.cjs"))],
        capture_output=True, text=True, encoding="utf-8", timeout=30, check=False,
    )
    assert resultado.returncode == 0, resultado.stdout + resultado.stderr


def test_el_frontend_registra_la_telemetria():
    js = (WEB / "app.js").read_text(encoding="utf-8")
    for marca in ("/integridad", "visibilitychange", "fullscreenchange", "clipboardData",
                  "beforeinput", "insertText", "keepalive", "fullscreenEnabled"):
        assert marca in js
    assert "getUserMedia" not in js
    assert '$("editor").addEventListener' in js or '["editor", "editor"]' in js


def test_la_telemetria_se_envia_antes_de_guardar_y_responder():
    js = (WEB / "app.js").read_text(encoding="utf-8")
    cuerpo = js.split("async function guardarEscrito", 1)[1].split("\n}", 1)[0]
    assert cuerpo.index("await enviarTelemetria") < cuerpo.index("/codigo")
    cuerpo = js.split("async function insertarDesdeIA", 1)[1].split("\n}", 1)[0]
    assert cuerpo.index("await enviarTelemetria") < cuerpo.index("/codigo")
    for inicio, ruta in [('$("btn-entregar").addEventListener', "/entregar"),
                         ('$("form-respuesta").addEventListener', "/respuestas")]:
        cuerpo = js.split(inicio, 1)[1].split("\n});", 1)[0]
        assert cuerpo.index("await enviarTelemetria") < cuerpo.index(ruta)


def test_el_inicio_explica_que_se_registra():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    assert "No guardamos lo que pegas ni las teclas que pulsas" in html
    assert "No usamos el micrófono. Si se ofrece la cámara, es opcional y se pide aparte" in html
    assert "no usamos cámara" not in html
    assert "las teclas que pulsas. No usamos el micrófono." in html  # punto, no coma
    assert html.index("No guardamos lo que pegas") < html.index('id="consentimiento"')
    assert 'id="btn-pantalla-completa"' in html
    assert "Pantalla completa (recomendada)" in html


@pytest.fixture
def entorno(tmp_path):
    store = InMemoryStore()
    runtime = Runtime(
        llm=FakeLLM(), models={"anonymizer": "falso", "assistant": "falso", "judge": "falso"},
        evaluator_key="clave-de-prueba", use_docker=False, use_ner=False, runs_dir=tmp_path,
    )
    app.dependency_overrides[get_runtime] = lambda: runtime
    app.dependency_overrides[get_store] = lambda: store
    yield TestClient(app), store
    app.dependency_overrides.clear()


def _crear(client) -> str:
    r = client.post("/sesiones", json={"consentimiento": True, "cv": DEMO_CV})
    assert r.status_code == 201
    client.headers["X-Sesion-Token"] = r.json()["token"]
    return r.json()["session_id"]


def test_explorar_la_api_viva_y_registrar_cada_peticion(entorno):
    client, store = entorno
    sid = _crear(client)  # A2 elige EJ-001, que es de modo "API viva"
    assert client.get(f"/sesiones/{sid}/ejercicio").json()["modo"] == "api_viva"

    r = client.post(f"/sesiones/{sid}/explorar", json={"ruta": "/orders", "params": {"limit": 100}})
    assert r.status_code == 200
    assert r.json()["status"] == 200
    assert r.json()["cuerpo"]["next_cursor"] == "c2"

    # La API de pruebas guarda estado en la sesión: el primer pedido de la página 2 da 429.
    pagina2 = {"ruta": "/orders", "params": {"limit": 100, "cursor": "c2"}}
    r = client.post(f"/sesiones/{sid}/explorar", json=pagina2)
    assert r.json()["status"] == 429
    assert "Retry-After" in r.json()["headers"]
    assert client.post(f"/sesiones/{sid}/explorar", json=pagina2).json()["status"] == 200

    events = store.get(sid).state.artifact.events
    explores = [e for e in events if e.kind == "explore"]
    assert [e.payload["status"] for e in explores] == [200, 429, 200]
    assert explores[1].payload["params"] == {"limit": 100, "cursor": "c2"}
    assert interaction_metrics(events).exploraciones == 3


def test_ejercicio_clasico_no_se_explora(entorno):
    client, store = entorno
    sid = _crear(client)
    store.get(sid).state.exercise_id = "EJ-002"  # modo clásico
    assert client.get(f"/sesiones/{sid}/ejercicio").json()["modo"] == "clasico"
    r = client.post(f"/sesiones/{sid}/explorar", json={"ruta": "/orders"})
    assert r.status_code == 409


def test_no_se_explora_despues_de_entregar(entorno):
    client, _ = entorno
    sid = _crear(client)
    client.post(f"/sesiones/{sid}/entregar")
    assert client.post(f"/sesiones/{sid}/explorar", json={"ruta": "/orders"}).status_code == 409


def test_sesion_inexistente(entorno):
    client, _ = entorno
    assert client.post("/sesiones/nada/explorar", json={"ruta": "/orders"}).status_code == 404


def test_el_frontend_se_sirve_en_app(entorno):
    client, _ = entorno
    r = client.get("/app/")
    assert r.status_code == 200
    assert "Nomos" in r.text and "app.js" in r.text
    assert client.get("/app/app.js").status_code == 200
    # El frontend del candidato nunca llama a los endpoints del evaluador.
    assert "/evaluador" not in client.get("/app/app.js").text
    # El token va en sessionStorage (muere con la pestaña), no en localStorage.
    assert "localStorage" not in client.get("/app/app.js").text
    assert client.get("/", follow_redirects=False).headers["location"] == "/app/"


def test_se_puede_empezar_sin_elegir_vacante(entorno):
    # Si GET /vacantes falla, el select queda con la opción vacía y la sesión igual se crea.
    client, _ = entorno
    html = client.get("/app/").text
    assert '<select id="vacante">' in html
    assert '<option value="">Sin puesto específico</option>' in html
    assert 'vacante_id: $("vacante").value || null' in client.get("/app/app.js").text


@pytest.mark.parametrize("ejercicio", ["EJ-001", "EJ-003"])
def test_la_ruta_sugerida_para_explorar_existe_en_el_ejercicio(entorno, ejercicio):
    # El panel arranca con la ruta del ejercicio asignado, no con una fija que en EJ-003 da 404.
    client, store = entorno
    sid = _crear(client)
    store.get(sid).state.exercise_id = ejercicio
    r = client.get(f"/sesiones/{sid}/ejercicio").json()
    ruta, _, query = r["exploracion"].partition("?")
    # Como `parametros()` de app.js: los valores solo con dígitos van como número.
    params = {k: int(v) if v.isdigit() else v
              for k, v in (p.split("=", 1) for p in query.split("&") if p)}
    assert client.post(f"/sesiones/{sid}/explorar",
                       json={"ruta": ruta, "params": params}).json()["status"] == 200


def test_ejercicio_clasico_no_sugiere_ruta(entorno):
    client, store = entorno
    sid = _crear(client)
    store.get(sid).state.exercise_id = "EJ-002"
    assert client.get(f"/sesiones/{sid}/ejercicio").json()["exploracion"] is None


def test_el_panel_no_trae_una_ruta_fija():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    assert 'value="/orders"' not in html
    js = (WEB / "app.js").read_text(encoding="utf-8")
    assert js.count("await prepararExploracion()") == 2  # al empezar y al retomar


def test_el_panel_de_tests_muestra_el_primer_fallo():
    js = (WEB / "app.js").read_text(encoding="utf-8")
    cuerpo = js.split('$("btn-tests").addEventListener', 1)[1].split("\n});", 1)[0]
    assert "r.primer_fallo" in cuerpo


# --- C0 · Activos locales y cabeceras de seguridad (§2.11, BQ-1) ------------------------------

VENDOR = WEB / "vendor"


def _manifiesto() -> dict[str, str]:
    import re
    texto = (VENDOR / "VENDOR.md").read_text(encoding="utf-8")
    return dict(re.findall(r"^\| `([^`]+)` \|.*\| `([0-9a-f]{64})` \|", texto, re.MULTILINE))


def test_vendor_coincide_con_su_manifiesto():
    import hashlib
    manifiesto = _manifiesto()
    archivos = {p.relative_to(VENDOR).as_posix() for p in VENDOR.rglob("*") if p.is_file()} - {"VENDOR.md"}
    assert archivos == set(manifiesto)  # nada sin registrar ni registrado de más
    for ruta, sha in manifiesto.items():
        assert hashlib.sha256((VENDOR / ruta).read_bytes()).hexdigest() == sha, ruta
    # El bundle no se parchea: sigue intentando la telemetría que la CSP bloquea.
    assert "odml.pa.googleapis.com" in (VENDOR / "mediapipe/vision_bundle.mjs").read_text(encoding="utf-8")
    assert "Apache License" in (VENDOR / "mediapipe/LICENSE").read_text(encoding="utf-8")
    assert "odml.pa.googleapis.com" in (VENDOR / "VENDOR.md").read_text(encoding="utf-8")


def test_el_html_no_carga_nada_de_otro_origen():
    import re
    for pagina in ("index.html", "evaluador.html", "privacidad.html"):
        html = (WEB / pagina).read_text(encoding="utf-8")
        assert not re.search(r"""(src|href)\s*=\s*["'](https?:)?//""", html), pagina
        assert "style=" not in html  # la CSP (`style-src 'self'`) bloquearía el estilo en línea
    for js in ("app.js", "camara.js", "evaluador.js"):
        codigo = (WEB / js).read_text(encoding="utf-8")
        assert not re.search(r"""(import|fetch)\s*\(\s*["'`]https?:""", codigo), js
    assert 'src="vendor/marked.min.js"' in (WEB / "index.html").read_text(encoding="utf-8")


@pytest.mark.parametrize("ruta", [
    "/app/", "/app/index.html", "/app/evaluador.html", "/app/privacidad.html", "/app/app.js",
    "/app/camara.js",
    "/app/styles.css", "/app/vendor/marked.min.js", "/app/vendor/mediapipe/vision_bundle.mjs",
    "/app/vendor/mediapipe/wasm/vision_wasm_internal.js",
    "/app/vendor/mediapipe/wasm/vision_wasm_internal.wasm",
    "/app/vendor/mediapipe/blaze_face_short_range.tflite",
    "/app/vendor/mediapipe/face_landmarker_sin_blendshapes.task", "/app/no-existe.js", "/vacantes",
])
def test_cabeceras_de_seguridad_en_app(entorno, ruta):
    from nomos.api.main import CSP
    client, _ = entorno
    r = client.get(ruta)
    csp = r.headers["content-security-policy"]
    assert csp == CSP
    directivas = dict(d.strip().split(" ", 1) for d in csp.split(";"))
    assert directivas["connect-src"] == "'self'"  # bloquea la telemetría de MediaPipe (BQ-1)
    assert directivas["form-action"] == "'self'" and directivas["object-src"] == "'none'"
    assert "unsafe-inline" not in csp and "'unsafe-eval'" not in csp
    assert r.headers["permissions-policy"] == "camera=(self), microphone=(), geolocation=()"


def test_wasm_se_sirve_con_su_tipo(entorno):
    client, _ = entorno
    r = client.get("/app/vendor/mediapipe/wasm/vision_wasm_internal.wasm")
    assert r.status_code == 200 and r.headers["content-type"] == "application/wasm"
    assert r.content[:4] == b"\0asm"
    mjs = client.get("/app/vendor/mediapipe/vision_bundle.mjs")
    assert mjs.headers["content-type"].startswith("text/javascript")
    tarea = client.get("/app/vendor/mediapipe/face_landmarker_sin_blendshapes.task")
    assert tarea.status_code == 200 and len(tarea.content) == 2_803_152


# --- C2 · Frontend de la cámara ----------------------------------------------------------------


def test_la_camara_solo_vive_en_camara_js():
    camara = (WEB / "camara.js").read_text(encoding="utf-8")
    assert "getUserMedia({ video: { width: 320, height: 240 }, audio: false })" in camara
    for prohibido in ("MediaRecorder", "toDataURL", "toBlob", "getImageData", "fetch(", "XMLHttpRequest",
                      "sendBeacon", "boundingBox", "keypoints"):
        assert prohibido not in camara, prohibido
    assert ".detections.length" in camara and 'runningMode: "VIDEO"' in camara
    for otro in ("app.js", "evaluador.js", "index.html", "evaluador.html"):
        assert "getUserMedia" not in (WEB / otro).read_text(encoding="utf-8"), otro
    # Limitación (web/GOTCHAS.md): este grep no mira el bundle de terceros; ahí lo cubre la CSP.


def test_el_modelo_no_trae_blendshapes():
    # ADR-P21v2, Decisión 1 (B-01): sin ese miembro, las expresiones no se pueden calcular.
    import hashlib
    import zipfile
    mediapipe = VENDOR / "mediapipe"
    with zipfile.ZipFile(mediapipe / "face_landmarker_sin_blendshapes.task") as z:
        assert z.namelist() == ["face_detector.tflite", "face_landmarks_detector.tflite",
                                "geometry_pipeline_metadata_landmarks.binarypb"]
        detector = hashlib.sha256(z.read("face_detector.tflite")).hexdigest()
    assert detector == hashlib.sha256((mediapipe / "blaze_face_short_range.tflite").read_bytes()).hexdigest()


def test_camara_v2_sin_blendshapes():
    camara = (WEB / "camara.js").read_text(encoding="utf-8")
    for requerido in ("outputFaceBlendshapes: false", "numFaces: 2", "face_landmarker_sin_blendshapes.task"):
        assert requerido in camara, requerido
    for prohibido in ("faceBlendshapes", "categoryName", "eyeLook", "eyeBlink"):
        assert prohibido not in camara, prohibido


def test_camara_v2_minimiza():
    # Ningún ángulo, razón del iris ni línea base sale de camara.js (ADR-P21v2, Decisión 5).
    camara = (WEB / "camara.js").read_text(encoding="utf-8")
    for prohibido in ("console.", "localStorage", "sessionStorage", "indexedDB"):
        assert prohibido not in camara, prohibido


def test_getusermedia_despues_del_consentimiento():
    js = (WEB / "app.js").read_text(encoding="utf-8")
    cuerpo = js.split("async function activarCamara", 1)[1].split("\n}", 1)[0]
    # Sin el 204 de POST /camara no se carga camara.js (que es quien llama a getUserMedia).
    assert cuerpo.index("await consentirCamara(true, nivel)") < cuerpo.index('import("./camara.js")')
    assert cuerpo.split('import("./camara.js")')[0].count("return SIN_CAMARA") == 1
    # La casilla arranca sin marcar y los dos botones de activar, deshabilitados hasta marcarla.
    html = (WEB / "index.html").read_text(encoding="utf-8")
    casilla = html.split('id="consentimiento-camara"', 1)[1].split(">", 1)[0]
    assert "checked" not in casilla
    assert '<button type="button" id="btn-camara-rostros" disabled>' in html
    assert '<button type="button" id="btn-camara-orientacion" disabled>' in html
    assert 'type="submit"' not in html.split('id="pantalla-camara"', 1)[1].split("</main>", 1)[0]
    # Denegado o fallido: se envía el evento y recién después se revoca.
    fallo = cuerpo.split("} catch (e) {", 1)[1]
    assert fallo.index("await enviarTelemetria()") < fallo.index("consentirCamara(false)")


def test_version_del_consentimiento_esta_en_el_html():
    from nomos.api.sessions import CONSENTIMIENTO_CAMARA_VERSION
    html = (WEB / "index.html").read_text(encoding="utf-8")
    assert f'data-version="{CONSENTIMIENTO_CAMARA_VERSION}"' in html
    assert html.count(CONSENTIMIENTO_CAMARA_VERSION) == 2  # en el formulario y en el texto visible


def test_pantalla_de_camara():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    pantalla = html.split('id="pantalla-camara"', 1)[1].split("</main>", 1)[0]
    for texto in ("Solo contar rostros", "Contar rostros y orientación", "No grabamos",
                  "no identificamos a nadie", "Si no la activas, no pierdes nada",
                  "no calcula tus expresiones, tus parpadeos ni tus emociones", "cientos de puntos",
                  "primeros 30 segundos", "métricas de uso a Google", "31/07/2027", "ARCO",
                  'href="privacidad.html"'):
        assert texto in pantalla, texto
    botones = pantalla.split('class="tres-botones"', 1)[1].split("</div>", 1)[0]
    etiquetas = [b.split(">", 1)[0] for b in botones.split("<button")[1:]]
    assert len(etiquetas) == 3
    for b in etiquetas:
        assert 'type="button"' in b and "primario" not in b, b  # el mismo peso (consentimiento libre)
    assert botones.index('id="btn-camara-rostros"') < botones.index('id="btn-camara-orientacion"') \
        < botones.index('id="btn-sin-camara"')
    css = (WEB / "styles.css").read_text(encoding="utf-8")
    assert ".tres-botones" in css
    assert 'id="btn-apagar-camara"' in html and "Cámara activa" in html
    assert 'id="camara" class="camara" role="group" aria-label="Cámara" hidden' in html
    assert "[hidden] { display: none !important; }" in css
    # Enter en la casilla no activa nada: el submit se anula.
    js = (WEB / "app.js").read_text(encoding="utf-8")
    assert '$("form-camara").addEventListener("submit", (ev) => ev.preventDefault());' in js


def test_el_nivel_viaja_al_servidor_y_a_la_camara():
    js = (WEB / "app.js").read_text(encoding="utf-8")
    consentir = js.split("function consentirCamara", 1)[1].split("\n}", 1)[0]
    assert "...(aceptado ? { nivel } : {})" in consentir  # sin nivel al rechazar o revocar
    # La casilla manda: sin marcarla, los botones de activar siguen deshabilitados y no deciden.
    bloquear = js.split("function bloquearCamara", 1)[1].split("\n}", 1)[0]
    assert 'todos || !$("consentimiento-camara").checked' in bloquear
    elegir = js.split("async function elegirNivel", 1)[1].split("\n}", 1)[0]
    assert elegir.split("\n")[1].strip() == 'if (!$("consentimiento-camara").checked || !decidirCamara) return;'
    activar = js.split("async function activarCamara", 1)[1].split("\n}", 1)[0]
    assert 'iniciarCamara({ video: $("camara-video"), nivel,' in activar
    assert 'registrarTelemetria("camara", { estado: "activada" })' in activar
    for boton, nivel in (("btn-camara-rostros", "rostros"), ("btn-camara-orientacion", "orientacion")):
        escucha = js.split(f'$("{boton}").addEventListener("click"', 1)[1].split("\n", 1)[0]
        assert f'"{nivel}"' in escucha, boton


def test_aviso_de_privacidad():
    html = (WEB / "privacidad.html").read_text(encoding="utf-8")
    for texto in ("privacidad-2026-11-21.1", "Quién trata tus datos", "Para qué", "Qué datos",
                  "Quién más los ve", "Decisiones", "Cuánto tiempo", "Tus derechos",
                  "consentimiento informado que firmaste"):
        assert texto in html, texto
    assert "{" not in html and "<script" not in html  # estático hasta CV-B2
    assert 'href="styles.css"' in html and '<html lang="es">' in html
    # El consentimiento general lo enlaza en el resumen y en el texto completo. Se abre en otra
    # pestaña: salir de la página a mitad del inicio o de la cámara perdería el CV o la decisión.
    inicio = (WEB / "index.html").read_text(encoding="utf-8").split('id="pantalla-camara"', 1)[0]
    enlace = '<a href="privacidad.html" target="_blank" rel="noopener">aviso de privacidad'
    assert inicio.count(enlace) == 2


def test_el_reloj_se_pide_despues_de_decidir_sobre_la_camara():
    # El servidor arranca el límite al decidir; usar segundos_restantes de POST /sesiones mostraría
    # un reloj que no coincide con el del servidor.
    js = (WEB / "app.js").read_text(encoding="utf-8")
    cuerpo = js.split('$("form-inicio").addEventListener', 1)[1].split("\n});", 1)[0]
    assert (cuerpo.index("await ofrecerCamara()") < cuerpo.index("await tiempoTrasCamara()")
            < cuerpo.index("iniciarReloj(segundos)"))
    retomar = js.split("async function retomarSesion", 1)[1].split("\n}", 1)[0]
    assert retomar.index("r.camara_pendiente ? await tiempoTrasCamara()") < retomar.index("iniciarReloj(segundos)")
    # Si la decisión no llegó al servidor (POST /camara falló), se reintenta «sin cámara» y se
    # vuelve a pedir el tiempo; se decide por camara_pendiente, no por un null de segundos.
    ayuda = js.split("async function tiempoTrasCamara", 1)[1].split("\n}", 1)[0]
    primero = ayuda.index("/estado")
    assert primero < ayuda.index("if (r.camara_pendiente)") < ayuda.index("consentirCamara(false)") \
        < ayuda.index("/estado", primero + 1) < ayuda.index("return r.segundos_restantes")
    assert "=== null" not in ayuda


def test_retomar_no_reenciende_la_camara():
    js = (WEB / "app.js").read_text(encoding="utf-8")
    cuerpo = js.split("async function retomarSesion", 1)[1].split("\n}", 1)[0]
    for llamada in ("ofrecerCamara", "activarCamara", "camara.js"):
        assert llamada not in cuerpo
    assert js.count("await ofrecerCamara()") == 1  # solo al crear la sesión, si se ofrece


def test_antes_de_entregar_y_al_salir_se_cierran_los_episodios():
    js = (WEB / "app.js").read_text(encoding="utf-8")
    entregar = js.split('$("btn-entregar").addEventListener', 1)[1].split("\n});", 1)[0]
    assert entregar.index("camara.cerrar()") < entregar.index("await enviarTelemetria")
    salir = js.split('window.addEventListener("pagehide"', 1)[1].split("\n});", 1)[0]
    assert salir.index("camara.cerrar()") < salir.index("keepalive")


def test_seguidor_de_camara_en_node():
    resultado = subprocess.run(
        ["node", "--test", str(Path(__file__).with_name("verificar-camara.cjs"))],
        capture_output=True, text=True, encoding="utf-8", timeout=30, check=False,
    )
    assert resultado.returncode == 0, resultado.stdout + resultado.stderr


def test_el_evaluador_ve_las_notas_de_las_alertas():
    # CV-F3 (L7): pintarAviso y pintarPuntaje con un DOM falso (verificar-evaluador.cjs): cada alerta
    # una vez con sus notas, los motivos ajenos a integridad se conservan y R9/R10 van como contexto.
    resultado = subprocess.run(
        ["node", "--test", str(Path(__file__).with_name("verificar-evaluador.cjs"))],
        capture_output=True, text=True, encoding="utf-8", timeout=30, check=False,
    )
    assert resultado.returncode == 0, resultado.stdout + resultado.stderr
    js = (WEB / "evaluador.js").read_text(encoding="utf-8")
    assert ".innerHTML" not in js and "insertAdjacentHTML" not in js  # el comentario lo nombra
