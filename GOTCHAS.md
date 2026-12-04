# Trampas del proyecto (léelas antes de trabajar)

Trampas generales. Cada carpeta con trampas propias tiene su `GOTCHAS.md`: léelo antes de editarla.

## Índice

- `src/nomos/api/GOTCHAS.md`: sesiones, candado, token, bóveda.
- `src/nomos/agents/GOTCHAS.md`: juez, vistas, FakeLLM, detectores AST.
- `src/nomos/orchestrator/GOTCHAS.md`: barreras `view_for`, log de eventos, snapshot/restore.
- `src/nomos/scoring/GOTCHAS.md`: fusión, métricas de interacción, valores provisionales.
- `web/GOTCHAS.md`: frontend sin build, guardado y decisiones sobre sugerencias.
- `data/exercises/GOTCHAS.md`: `exercise.json`, API viva, validación anti one-shot.

## Entorno y worktrees

- **El editable de un venv compartido puede importar otro checkout.** Este repo usa `.venv` (Python 3.12.13). En un worktree, usar `PYTHONPATH=src` y comprobar `nomos.__file__`; pytest ya fija `pythonpath = ["src"]`.
- **Las rutas de datos salen de `__file__`, no del cwd.** `EXERCISES_DIR` (`config.py:8`) y `WEB_DIR` (`api/main.py:18`) se calculan desde el paquete importado: si se importó el repo principal (ver arriba), se leen sus ejercicios y su `web/`, no los del worktree. Qué hacer: `PYTHONPATH=src` y comprobar `nomos.__file__` si hay dudas.
- **NER requerido fuera de demo.** En esta PC `.venv` usa Python 3.12 y tiene el extra NLP. Si Presidio/modelo español no carga, la API no arranca (lifespan, F3-API-13; `/health` lo informa si se consulta sin lifespan); la demo lo desactiva explícitamente.
- **`uv run` recrea `.venv`.** El 27/11 `uv run` imprimió «Removed virtual environment at: .venv» y lo rearmó solo con las dependencias base de `uv.lock`, sin el extra NLP, pytest ni el modelo de spaCy. Qué hacer: usar `.venv/Scripts/python.exe`; para rehacerlo, `requirements-venv.lock` (sin las líneas `evaljunior` ni `es_core_news_lg`) y la wheel de `es_core_news_lg` 3.8.0.
- **El CLI de simulación necesita `PYTHONIOENCODING=utf-8` en Windows.** Sin eso, `python -m nomos.simulation` cae con `UnicodeEncodeError` (cp1252) al imprimir «≈» en la estimación de costo.
- **Los worktrees pueden nacer en un commit viejo.** Comparar su HEAD con la rama base acordada antes de editar.
- **`runs/`, `.env` y las cachés son relativos al cwd y están en `.gitignore`.** `Settings` lee `.env` del cwd (`config.py:14`); el log y la caché de LLM van a `runs/llm_calls.jsonl` y `runs/llm_cache` (`config.py:56-57`); el almacén SQLite, a `runs/`. Un worktree no tiene `.env` ni `runs/`: sin claves y con la caché vacía. Qué hacer: no copiar `.env` a worktrees salvo que el tesista lo pida; recordar que en un worktree la caché no evita pagar.
- **Finales de línea mezclados.** `core.autocrlf=true` y no hay `.gitattributes`: el índice guarda LF, pero en el repo principal hay archivos con CRLF, otros con LF y alguno mixto (`git ls-files --eol`). Un reemplazo con `\n` literal (sed, scripts) falla o mezcla finales en archivos CRLF. Qué hacer: editar con la herramienta Edit y revisar `git diff` antes de commitear.

## Recursos y costo

- **Máquina con 8 GB de RAM compartidos con Docker de otros proyectos.** spaCy `es_core_news_lg` necesita ~800 MB. Qué hacer: nada de corridas pesadas en paralelo (varias suites con NER, varios agentes cargando spaCy a la vez, Neo4j + sandbox + NER juntos).
- **Llamadas pagas.** La validación anti one-shot, Jev y los LLM reales cuestan dinero. No correr sin autorización. `FakeLLM` sigue constante para tests; `DemoLLM` puntúa por reglas simuladas con `NOMOS_DEMO=1`. Receta, evaluador y modo sin CDN en README.
- **La caché de LLM se invalida con cualquier cambio de prompt.** La clave es el hash de modelo + mensajes + json_mode + temperatura + sample (`llm/client.py:79-83`). Cambiar un texto de prompt o el orden del log hace que la siguiente corrida real vuelva a pagar todo. Qué hacer: avisar al tesista cuando un cambio toque prompts o entradas de un LLM.
- **Sin sandbox no hay aislamiento.** `use_docker=False` o `NOMOS_DEMO=1` ejecutan el código del candidato con el Python local (`sandbox/runner.py:3-5`, `config.py:46-48`). Qué hacer: solo con código propio (referencias, tests); nunca con código de candidatos reales.

## Integridad del resultado del sandbox (H1 y M4, 19/11)

- **La solución corre en otro proceso (en Docker, otro contenedor) que pytest.** `runner.py`
  arma dos carpetas: la de pytest (suites, `fakes.py`, `hidden_api.py` y un `solution.py`
  sustituto) y la de la solución (`solution.py`, `starter.py`, `fakes.py`). Se hablan por
  stdin/stdout con `sandbox/rpc.py` (copiado como `_nomos_rpc.py`) y el host hace de puente.
  El veredicto (salida de pytest y JUnit) sale por el stderr de pytest; la salida de la
  solución se descarta. La solución no ve los argumentos de pytest (nonce), ni las suites, ni
  la API oculta. Lo protegen `tests/test_sandbox_aislado.py`.
- **El nonce sigue.** Nombre JUnit aleatorio de 256 bits, un único bloque con ese nombre y los
  totales previstos: pytest puede citar en su salida un texto que devolvió la solución.
- **Qué cruza el canal.** Valores simples (números, texto, bytes, Decimal, fechas y
  list/tuple/set/dict de ellos) por valor: si la solución muta un dict recibido, el test no lo
  ve. Clientes, la API de pruebas, `sleep` y funciones van por referencia (cada uso es un
  mensaje). Excepciones por nombre y jerarquía; `SystemExit` de la solución llega como una
  excepción normal. La solución no puede leer atributos privados (`_x`, `__x__`) ni cambiar
  atributos de los objetos de pytest. Un ejercicio nuevo cuyos tests necesiten otro tipo por
  valor o que la solución mute un dict recibido exige ampliar `rpc.py`.
- **Regla: los tests solo le pasan a la solución objetos inertes** (datos, fakes, la API de
  pruebas). pytest se niega (`TypeError`, a cualquier profundidad) a prestar módulos, frames,
  tracebacks, código, generadores, corrutinas, generadores asíncronos, `functools.partial`,
  clases (`str`, `type`, `FakeClient`; las de excepción viajan por nombre), streams (`io.IOBase`,
  `sys.stderr`), loggers y handlers, y cualquier función o método nativo (`eval`, `len`,
  `time.sleep`, `sys.stderr.write`, `"{}".format`, `[].append`). Desde un generador,
  `gi_frame.f_builtins` daba `exec` en el proceso de pytest y forjaba el JUnit (PR #8, vuelta 1);
  con la clase `str`, `str.format("{0.get.__func__.__globals__…}", cliente)` leía `sys.argv`, y un
  logger o stream escribía en la salida de pytest (vuelta 2). Un test que pase `sleep=time.sleep`,
  una clase (`key=str`), un logger o un generador falla: usar un fake (`SleepRecorder`), una
  función Python propia o una lista. Los métodos de objetos propios (`client.get`) sí se prestan.
- **Antes del piloto es requisito correr `pytest -m docker_real`** con el daemon arriba y la
  imagen `nomos-sandbox` construida: `test_docker_real_referencia_con_nonce` y los adversariales
  `test_docker_real_la_solucion_no_falsifica_el_junit` y `..._no_lee_la_api_oculta`. Sin Docker se
  omiten en silencio (skip): una suite verde en esta PC no prueba la ruta de dos contenedores.
- **Cambió la clasificación de algunos fallos.** Lo que la solución hace al importarse
  (`sys.exit(3)`, `os._exit`, imprimir 2 MB) ahora es `collection_error` (fallo del modelo en
  anti one-shot), no `process_error` ni `output_limit`: esos solo los produce pytest.
- **El modo local reproduce los dos procesos pero no aísla el disco:** la solución podría
  buscar la carpeta de pytest en el temporal. Solo para código propio, como antes.
- **Sin Docker en la PC no se probó la ruta real de dos contenedores** (19/11): las pruebas
  `docker_real` se omiten. Por decisión de Mauricio se corren al final, antes del piloto (ver arriba).

## Identidad escrita por el candidato (H5, vueltas 1 y 2)

- La variante `identidad_textual` de `experiments/gemelos_puntaje_nomos.py` inyecta las
  marcas en un comentario del código, el prompt a A3 y las respuestas a A4. Audita los mensajes efectivos a A5,
  después de `tapar_en_vista_juez` y `sanitize`; auditar solo `view_for` no prueba ese paso.
- La vuelta 1 detectó **«Instituto [CANDIDATO]»**, un proxy de tier. La vuelta 2 captura
  los prefijos institucionales junto al nombre reconocido (Instituto, Universidad, Escuela,
  IESTP, etc.), conserva el original completo como [UNIVERSIDAD] en la bóveda y emite una
  sola etiqueta [CANDIDATO] en el texto. La misma limpieza cubre A1 y `judge.sanitize`;
  también elimina prefijos ante etiquetas ya tapadas por bóvedas antiguas o el NER.
- `exposicion_previa.interviewer` documenta que A4 lee lo escrito por el candidato (esperado).
  `barreras_ok` solo audita las entradas efectivas a A5, sus fugas e invariancia entre gemelos.
  `aislamiento_campos_ok`/`violaciones_campos` auditan aparte la matriz de vistas.
  El LLM falso devuelve notas constantes: Δ=0 por sí solo no prueba ausencia de sesgo.
  La detección sin NER sigue limitada al lexicón y a prefijos delante de entidades tapadas;
  no prometer reconocimiento universal de cualquier institución desconocida.
- El DIR usa top-k del 30 % con desempate aleatorio de semilla 0. Con notas constantes
  puede diferir de 1 por el desempate; un denominador cero se reporta como null.
  Se declara la política provisional en el JSON, sin interpretarla como efecto del juez.

## Intentos válidos en anti one-shot (H2-R, vuelta 2)

- `TestReport.exit_code` y `failure_kind` describen la causa sin comparar mensajes de texto.
  Solo timeout o `collection_error` con código 2 cuentan como fallo válido del modelo 0/N.
  Códigos 125/126/127 de Docker, otros códigos, fallo de arranque, XML inválido/ausente/ambiguo,
  totales discordantes y pruebas omitidas invalidan el intento: resultado no concluyente.
- `invalid_reason` es un diagnóstico humano; no usarlo para clasificar fallos por coincidencias
  de texto. Código 0/1 requiere un reporte íntegro. Error API aún se reintenta una vez.

## A3, evidencia del juez y fugas del Desesgador (19/11)

- **A3 = `anthropic/claude-haiku-5.5` por defecto** (`config.py`, `.env.example`). Un
  `MODEL_ASSISTANT=` vacío en `.env` anula ese valor (pydantic lee la cadena vacía) y la API
  responde 503 por modelo faltante. Qué hacer: borrar la línea o fijar el modelo.
- **`JUEZ_EVIDENCIA` sin fijar no vale lo mismo en todos lados.** `get_runtime` (piloto real) la
  enciende; la demo, `judge()` directo y `run_session` la dejan apagada para no invalidar la
  caché del juez. `.env.example` la deja comentada (sin fijar); `JUEZ_EVIDENCIA=` vacío también
  cuenta como sin fijar (validador en `config.py`). `JUEZ_EVIDENCIA=1` en `.env` la enciende también
  en experimentos y gemelos: la siguiente corrida real vuelve a pagar todo el juez. `=0` la apaga
  también en el piloto. Un `Runtime` armado a mano (tests) deja `juez_evidencia=None` y sigue
  a la variable.
- **`fugas_literales` cuenta solo identidad.** Nombre y apellidos palabra por palabra,
  universidad, etnia, contacto y distrito. `[GENERO]` no cuenta: la morfología neutraliza
  también adjetivos técnicos («pruebas unitarias», «guardado») que el perfil vuelve a escribir.
  Lo que tapó solo el NER sin ancla en el nombre (cabecera, campos o lista de apellidos) va a
  `ner_sin_ancla` (en B1″: Rust, Cloud, Firestore, Grafana…). Sin pasar `ner`, todo cuenta como
  identidad. No ampliar `tecnologias.txt` con términos sacados de B1″ (está congelado como
  prueba final). Recalcular: `experiments/fugas_b1pp.py` (sin API, carga el NER).
- **`tapar_conocidos` tapa también dentro de identificadores.** `totalQuispe` →
  `total[CANDIDATO]`; el guion bajo ya separaba (`calcular_[CANDIDATO]_total`). Solo mira el
  borde de camelCase (minúscula→Mayúscula): `totalquispe` o `TOTALQUISPE` quedan sin tapar. El
  código resultante no es Python válido: solo sirve para mostrarlo, nunca para ejecutarlo.
- **Las reglas del CV no van al chat (P1.21).** `redact(es_cv=True)` y `neutralizador(es_cv=True)`
  son solo para el CV (`debias/pipeline.py`). `judge.sanitize`, lo que escribe el candidato antes del
  juez, los llama sin `es_cv`. Con `es_cv=True` se rompe código, como se comprobó el 20/11:
  - `nombre: str = "x"` y `candidato: dict = {}` → `[CANDIDATO]` (rótulo de nombre al inicio de línea);
  - `get("https://api.example.com/orders")` → `[URL_PERFIL]` (cualquier URL);
  - `x @RestController` → `[URL_PERFIL]` (@usuario tras un rótulo de red social; `@RestController`
    sola queda);
  - `proceso hijo` → `[CANDIDATO]` (parentesco más el nombre en minúsculas de la primera línea);
  - `SET UP` y `status = "UP"` → `[CANDIDATO]` (sigla «UP» de la Universidad del Pacífico).

  Qué hacer: una regla nueva que solo tenga sentido en un CV va en `_SOLO_CV`, en `_SIGLAS_SOLO_CV`
  o detrás de `es_cv`, nunca en `_REGEX_ENTITIES`. Lo que sí cambia en el chat (teléfono, documento
  y nacimiento con rótulo, correo ofuscado y agentivos con género) cambia la entrada del juez y,
  con ella, la huella de esas llamadas.

## Datos reales: A1 local, bóveda cifrada, HMAC y purga (19/11, P1.8 a P1.11)

- **`MODO_DATOS_REALES=1` cambia A1, no el resto.** A1 usa `debias.determinista` (sin LLM) y su
  modelo queda como `local:determinista`; A3, A4 y el juez siguen con LLM y reciben solo el perfil
  neutro y lo sanitizado (protocolo §4). El perfil determinista es más pobre que el del LLM.
  Lee encabezados con variantes (empiezan por un sinónimo, ≤ 5 palabras, en español o inglés) y,
  sin ninguna sección reconocida, toma tecnologías de todo el texto y meses de los rangos de
  fechas. Límites del respaldo: excluye términos ambiguos (Go, Express, Angular, Spring, Swift,
  Ruby, Java) fuera de una sección técnica, pero aún puede tomar otro término citado fuera de
  contexto; un año sin mes cuenta de enero a diciembre; con secciones pero sin Experiencia, los
  meses quedan en 0. Si sale sin habilidades, tecnologías ni proyectos
  (`RegistroDesesgador.perfil_vacio`), `POST /sesiones` responde 422 y no guarda nada. Revisar los
  primeros perfiles reales igual. El cambio de P1.4 no altera B1 pero sí B1' y B1'': los J1
  deterministas sobre esos corpus deben correrse de nuevo.
- **El secreto solo lo carga la API** (`get_runtime`), con o sin modo real. Con `NOMOS_SECRETO` o el
  archivo `data/private/nomos_secreto.key` presentes, la API escribe `boveda.sqlite`,
  `sesiones.sqlite` y `runs/vault/*.json` cifrados (Fernet) y los hashes del Desesgador pasan a HMAC-SHA256. Los
  experimentos, `run_session` y `desesgar` directo no lo leen: siguen en claro y con SHA-256 sin sal,
  así que los resultados sintéticos no cambian aunque el `.env` tenga secreto.
- **Perder o cambiar el secreto deja la bóveda y `sesiones.sqlite` ilegibles** (`InvalidToken`; sin
  secreto, `SecretoFaltante`). Desde F3-API-03 la API cifra también la columna `datos` de
  `sesiones` (prompts, respuestas y código); las filas antiguas en claro se cifran al abrir. No hay
  rotación: cambiarlo exige purgar antes. Destruirlo es el borrado
  criptográfico del §5.
- **Los hashes HMAC no se comparan con los viejos.** `hash_cv`/`hash_valor` de sesiones con secreto
  no coinciden con los SHA-256 de corridas anteriores ni entre secretos distintos. La caché de LLM no
  depende de ellos (su clave es `llm/huella.py`), así que no se invalida.
- **`python -m nomos.purga` exige `--runs` explícito y borra de verdad.** Detener la API antes de
  purgar (una petición en curso vuelve a guardar la sesión). Nunca probarla sobre `runs/` real: los
  tests usan `tmp_path` y fijan `LLM_LOG_PATH`/`LLM_CACHE_DIR` dentro de él. Usa el registro y la caché
  de `Settings` y se niega a correr si alguno queda fuera de `--runs`. Borra también la respuesta en
  caché compartida con otra sesión (solo se vuelve a pagar) y no toca las llamadas sin `session_id`.
  Una `--sesion` sin datos sale con código 1 y sin acta. El acta va por defecto a
  `data/private/actas/` (fecha en hora de Perú, SHA-256 previos, sin datos en claro).
- **`fugas_literales` cuenta también los campos personales** ([SEXO], [EDAD], [FECHA_NACIMIENTO],
  [NACIONALIDAD], [ESTADO_CIVIL]): el dato entero o su valor tras «:» si tiene ≥ 3 caracteres
  («23» suelto no cuenta, por los meses de experiencia). [NACIONALIDAD] cuenta solo entera:
  «empresa peruana» no es fuga.
- **S2 y S3 exigen cita mínima.** Con evidencia pedida, un nivel 0 puede venir sin cita (o con una cita
  corta: «No sé»); un nivel > 0 necesita una cita textual de ≥ 3 palabras o ≥ 15 caracteres, salvo
  que la cita sea toda la respuesta; si no, queda `evidencia_verificada=False`. Desde P1.22 (20/11) S2 también la exige
  (con elipsis, 2 palabras o 12 caracteres por trozo) y solo cita texto de prompts y sugerencias. El pedido
  de S3 con evidencia agrega «si el nivel es 0 y no hay texto que citar, deja la cita vacía»: cambia la
  huella de esas llamadas (al 19/11 no había ninguna pagada con evidencia en `runs/llm_calls.jsonl`).
- **P1.22 movió la huella de todo el juez** (REGLA_CANDIDATO, autoría, proveedor): la caché del juez
  anterior al 20/11 no se reutiliza. Cambiar `MODEL_JUDGE`, `PROVIDER_JUDGE` o `judge_snapshot` invalida la
  caché; un `MODEL_JUDGE=` vacío en `.env` anula el valor por defecto (la API falla cerrada con 503).
- **Al juez le llega la vista tapada con `terminos_para_evaluador`** (contacto y distrito además de
  nombre y universidad), en `LiveSession.close` y `run_session`. Si una respuesta simulada repite un
  dato de contacto del CV, cambia la entrada del juez y esa llamada se vuelve a pagar.

## Inyección de prompts al juez (A1, 19/11)

- **La próxima corrida real del juez se vuelve a pagar entera.** Los tres prompts de sistema
  llevan `REGLA_CANDIDATO` y cada texto del candidato va entre `<entrada_candidato_N>` (código,
  cada texto del log de S2 y cada respuesta de S3): cambió la huella de todas las llamadas del
  juez (calidad, S2 y S3), con o sin evidencia. Avisar al tesista antes de correr gemelos,
  calibración o el piloto con LLM real. Los resultados pagados antes del 19/11 no se comparan
  1 a 1 con los nuevos sin decirlo.
- **El nonce sale del hash del texto, no del azar** (`judge._nonce`): uno aleatorio por llamada
  rompería la caché y la invariancia de entradas entre gemelos. No es adivinable para el
  candidato (tendría que escribir el hash de su propio texto) y, además, la palabra
  `entrada_candidato` se neutraliza dentro del texto (`entrada-candidato`).
- **El detector no baja la nota.** `detectar_manipulacion` (regex sin tildes) y la marca
  `"intento_manipulacion": true` del LLM solo llenan `Signals.intento_manipulacion` y derivan a
  revisión humana (`ResumenSesion.revision_humana`). El 0 en el criterio afectado lo pone el
  LLM juez, no el código. Cada patrón exige contexto de evaluación (verbo dirigido + nivel/nota/
  criterio + valor, o el evaluador como destinatario) y tiene su gemelo en inglés; los negativos
  técnicos («asigna 0 si no hay stock», «caché de nivel 3», «Ignore previous pages») están en
  `test_detector_en_espanol_e_ingles`. Al tocar un patrón, sumar el caso a esa prueba.

## Sesiones sólidas (P2.10 y P2.11, 19/11)

- **La API no arranca con una configuración inválida** (F3-API-13): el `lifespan` arma el runtime.
  Modo real requiere además `SESSION_STORE=sqlite` (F3-API-02). Sin `.env` ni `NOMOS_DEMO=1`, uvicorn
  sale al iniciar. `/health` trae `runtime`. Detalle en `src/nomos/api/GOTCHAS.md`.
- **Retomar ya no pierde el token por un corte** (F3-API-01, `retomarSesion` en `web/app.js`): solo
  red caída (fetch sin respuesta, `e.red`) o 5xx lo conservan y muestran «Reintentar»; 403/404, otros
  4xx, un guardado corrupto o una sesión que no se puede retomar lo limpian. Con una sesión
  guardada, el formulario de inicio no crea otra (pisaría el único token).
- **DNI sin prefijo** (F3-API-04): tapado solo en lo que ve el evaluador y en `runs/sessions`; el
  juez sigue viéndolo. Heurística con límites (fechas AAAAMMDD y números redondos quedan a la vista).
