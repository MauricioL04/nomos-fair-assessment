// Frontend del candidato. Sin paso de build: HTML + JS de módulo contra la API de sesión.
// El candidato nunca recibe su CV procesado, su perfil, su puntaje ni la bóveda: la API no los
// expone por las rutas de /sesiones, y este archivo no llama a las rutas del evaluador.

const API = ""; // mismo origen (la API sirve este frontend en /app)
const GUARDADO_MS = 1500; // espera tras la última tecla antes de guardar lo escrito a mano

const $ = (id) => document.getElementById(id);
let sesion = null;
let tokenSesion = null;
const CLAVE_SESION = "nomos.sesion";

// --- Utilidades ------------------------------------------------------------------------------

function mostrar(pantalla) {
  for (const p of document.querySelectorAll(".pantalla")) p.hidden = p.id !== pantalla;
  document.querySelector(`#${pantalla} h2`)?.focus(); // el lector de pantalla oye dónde está
}

function estado(texto) {
  $("estado").textContent = texto;
}

// Nunca afirma «guardado»: si el servidor no respondió, no se sabe (GOTCHAS: aviso de red).
const SIN_CONEXION = "No pudimos conectar con el servidor. Revisa tu conexión e intenta de nuevo.";
// 422 de un campo con aviso propio: el mismo texto que la validación en el cliente.
const CV_LARGO = "El texto del CV supera 50 000 caracteres: quita lo que no sea tu experiencia o sube el archivo.";
const CV_PESADO = "El archivo supera 5 MB: expórtalo sin imágenes o pega el texto del CV.";
const AVISO_422 = {
  cv: CV_LARGO, cv_archivo: CV_PESADO,
  codigo: "Tu código supera 50 000 caracteres: acórtalo para poder guardarlo.",
};
let enCurso = null; // botón de la acción en curso: su error se muestra junto a él

function error(texto) {
  const el = $("error");
  el.textContent = texto;
  el.hidden = !texto;
  if (!texto) return;
  // Error de fondo (autoguardado, reloj, retomar): bajo la barra fija, sin robar el foco ni mover
  // la página mientras el candidato escribe (WCAG 3.2.2).
  if (!enCurso || enCurso.closest(".pantalla")?.hidden) {
    $("barra").after(el);
    return;
  }
  // Error de una acción del candidato: junto a su botón, a la vista y con el foco.
  enCurso.parentElement.after(el);
  el.scrollIntoView({ block: "nearest" });
  el.focus();
}

// Un solo envío por acción (doble clic, Ctrl+Enter repetido): el botón queda deshabilitado y con
// su texto de espera hasta que termina. Si falla, el estado vuelve a como estaba.
async function ocupado(boton, texto, fn) {
  if (boton.disabled) return false;
  const antes = boton.textContent;
  const estadoAntes = $("estado").textContent;
  boton.disabled = true;
  boton.textContent = texto;
  boton.setAttribute("aria-busy", "true");
  enCurso = boton;
  try {
    await fn();
    return true;
  } catch (e) {
    console.warn(e);
    if (!$("error").textContent) error("No se pudo completar la acción. Intenta de nuevo.");
    estado(estadoAntes);
    return false;
  } finally {
    enCurso = null;
    boton.disabled = false;
    boton.textContent = antes;
    boton.setAttribute("aria-busy", "false");
  }
}

async function llamar(metodo, ruta, cuerpo, silencioso = false) {
  if (!silencioso) error("");
  const resp = await fetch(API + ruta, {
    method: metodo,
    headers: {
      ...(cuerpo === undefined ? {} : { "Content-Type": "application/json" }),
      ...(tokenSesion ? { "X-Sesion-Token": tokenSesion } : {}),
    },
    body: cuerpo === undefined ? undefined : JSON.stringify(cuerpo),
  }).catch((e) => {
    console.warn(e);
    if (!silencioso) error(SIN_CONEXION);
    throw Object.assign(new Error(SIN_CONEXION), { red: true }); // red caída o servidor apagado
  });
  if (!resp.ok) {
    let detalle = null;
    try {
      detalle = (await resp.json()).detail ?? null;
    } catch {
      /* cuerpo vacío */
    }
    // En pantalla, lenguaje claro; el código y el detalle técnico van a la consola.
    console.warn(`${metodo} ${ruta}: ${resp.status}`, detalle ?? resp.statusText);
    // Un `detail` de texto lo escribió el servidor para el candidato (p. ej. el PDF protegido o
    // sin texto); el arreglo de Pydantic se traduce por campo y, si no se conoce, va el genérico.
    const campo = Array.isArray(detalle) ? detalle[0]?.loc?.at(-1) : null;
    const msg = AVISO_422[campo] ?? (resp.status >= 500 ? SIN_CONEXION
      : typeof detalle === "string" ? detalle
      : resp.status === 422 ? "Revisa los datos del formulario."
      : "No se pudo completar la acción. Intenta de nuevo.");
    if (!silencioso) error(msg);
    throw Object.assign(new Error(msg), { status: resp.status });
  }
  return resp.status === 204 ? null : resp.json();
}

// --- Integridad: metadatos separados del log que califica el juez ----------------------------

const telemetria = [];
let capturar = false;
let envioTelemetria = null;
let caracteresTecleados = 0;
let maxCps = 0;
const ventanaTeclas = []; // solo instantes y cantidades, nunca las teclas

function registrarTelemetria(tipo, datos) {
  if (sesion && capturar) telemetria.push({ tipo, t: Date.now(), ...datos });
}

function agregarTecleo() {
  if (!caracteresTecleados) return;
  registrarTelemetria("tecleo", { chars: caracteresTecleados, max_cps: maxCps });
  caracteresTecleados = maxCps = 0;
}

async function enviarTelemetria() {
  if (!sesion || !capturar) return;
  agregarTecleo();
  // Un guardado que llega durante el envío del paste espera ese mismo envío.
  if (envioTelemetria) {
    await envioTelemetria;
    if (telemetria.length) await enviarTelemetria();
    return;
  }
  envioTelemetria = (async () => {
    while (telemetria.length) {
      const lote = telemetria.splice(0, 100);
      try {
        await llamar("POST", `/sesiones/${sesion}/integridad`, { eventos: lote }, true);
      } catch (e) {
        if (e.status >= 400 && e.status < 500) continue; // lote rechazado: descartar
        telemetria.unshift(...lote); // red o 5xx: reintentar sin perder eventos
        throw e;
      }
    }
  })();
  try {
    await envioTelemetria;
  } finally {
    envioTelemetria = null;
  }
}

setInterval(() => {
  void enviarTelemetria().catch(() => {});
  // Un autoguardado caído por red o 5xx se reintenta solo; un 4xx (p. ej. 409) no.
  if (reintentarGuardado && !guardando && pendiente === null) void guardarEscrito().catch(() => {});
}, 10000);

function cantidadSeleccionada(el) {
  if (typeof el.selectionStart === "number") return el.selectionEnd - el.selectionStart;
  return String(window.getSelection() ?? "").length;
}

for (const [id, zona] of [["editor", "editor"], ["prompt", "chat"], ["mensajes", "chat"],
                           ["enunciado", "enunciado"], ["respuesta", "respuesta"]]) {
  const el = $(id);
  if (zona !== "enunciado") el.addEventListener("paste", (ev) => {
    if (!capturar) return;
    const texto = ev.clipboardData?.getData("text/plain") ?? "";
    registrarTelemetria("pegado", { zona, texto: texto.slice(0, 50000) });
    void enviarTelemetria().catch(() => {});
  }, true);
  // `drop` cubre insertFromDrop también cuando beforeinput no trae el texto.
  if (zona !== "enunciado") el.addEventListener("drop", (ev) => {
    if (!capturar) return;
    const texto = ev.dataTransfer?.getData("text/plain") ?? "";
    registrarTelemetria("pegado", { zona, texto: texto.slice(0, 50000) });
    void enviarTelemetria().catch(() => {});
  }, true);
  for (const tipo of ["copy", "cut"]) el.addEventListener(tipo, (ev) => {
    registrarTelemetria("copia", { zona, chars: cantidadSeleccionada(ev.target) });
  }, true);
}

$("editor").addEventListener("beforeinput", (ev) => {
  if (!capturar || ev.inputType !== "insertText" || !ev.data) return;
  const t = Date.now();
  const chars = ev.data.length;
  caracteresTecleados += chars;
  ventanaTeclas.push({ t, chars });
  while (ventanaTeclas.length && t - ventanaTeclas[0].t >= 1000) ventanaTeclas.shift();
  maxCps = Math.min(1000, Math.max(maxCps, ventanaTeclas.reduce((n, tecla) => n + tecla.chars, 0)));
}, true);

const salidas = new Map();
function salir(causa) {
  if (sesion && capturar && !salidas.has(causa)) salidas.set(causa, Date.now());
}
function volver(causa) {
  if (!salidas.has(causa)) return;
  const duracion_ms = Math.min(86400000, Math.max(0, Date.now() - salidas.get(causa)));
  salidas.delete(causa);
  registrarTelemetria("salida", { causa, duracion_ms });
}
document.addEventListener("visibilitychange", () => {
  if (document.hidden) salir("oculta");
  else volver("oculta");
});
window.addEventListener("blur", () => salir("desenfoque"));
window.addEventListener("focus", () => volver("desenfoque"));
document.addEventListener("fullscreenchange", () => {
  registrarTelemetria("pantalla_completa", { estado: document.fullscreenElement ? "activada" : "salida" });
});
$("btn-pantalla-completa").addEventListener("click", async () => {
  if (!document.fullscreenEnabled) {
    registrarTelemetria("pantalla_completa", { estado: "no_disponible" });
    return;
  }
  try {
    await document.documentElement.requestFullscreen();
  } catch {
    registrarTelemetria("pantalla_completa", { estado: "rechazada" });
  }
});
window.addEventListener("pagehide", () => {
  if (!sesion || !capturar) return;
  if (camara) registrarEpisodios(camara.cerrar());
  agregarTecleo();
  while (telemetria.length) {
    const eventos = telemetria.splice(0, 100);
    void fetch(API + `/sesiones/${sesion}/integridad`, {
      method: "POST", keepalive: true,
      headers: { "Content-Type": "application/json", "X-Sesion-Token": tokenSesion },
      body: JSON.stringify({ eventos }),
    }).catch(() => {});
  }
});

// --- Cámara opcional (§2.11): solo con consentimiento propio y solo episodios -----------------
// La cámara se pide en camara.js, que se carga solo después del 204 de POST /camara (C1 y C11).
// Al retomar la sesión la cámara no se reenciende: quien quiera, la activa en otra sesión.

let camara = null; // { cerrar(), apagar() } mientras está encendida
let decidirCamara = null;
const SIN_CAMARA = "No pudimos usar la cámara. Sigues sin ella, sin ningún cambio en tu evaluación.";

function registrarEpisodios(eventos) {
  for (const { tipo, t, duracion_ms } of eventos) registrarTelemetria(tipo, { t, duracion_ms });
}

// `nivel` («rostros» u «orientacion») solo viaja al aceptar: al rechazar o revocar no hay nivel.
function consentirCamara(aceptado, nivel) {
  // La versión sale del propio texto que leyó el candidato (data-version de index.html).
  const version = $("form-camara").dataset.version;
  const cuerpo = { aceptado, version, ...(aceptado ? { nivel } : {}) };
  return llamar("POST", `/sesiones/${sesion}/camara`, cuerpo, true);
}

function ofrecerCamara() {
  $("consentimiento-camara").checked = false;
  bloquearCamara(false);
  mostrar("pantalla-camara");
  estado("Cámara opcional");
  $("t-camara").focus?.();
  return new Promise((resolver) => { decidirCamara = resolver; });
}

async function activarCamara(nivel) {
  try {
    await consentirCamara(true, nivel);
  } catch {
    return SIN_CAMARA; // sin el 204 no se pide la cámara
  }
  try {
    const { iniciarCamara } = await import("./camara.js");
    camara = await iniciarCamara({ video: $("camara-video"), nivel,
      alEvento: (evento) => registrarEpisodios([evento]),
      alConteo: (n) => { $("camara-rostros").textContent = `Rostros: ${n}`; },
    });
    registrarTelemetria("camara", { estado: "activada" }); // sin el nivel: ya lo guardó POST /camara
    $("camara").hidden = false;
    return null;
  } catch (e) {
    registrarTelemetria("camara", { estado: e.name === "NotAllowedError" ? "denegada" : "no_disponible" });
    // Primero se envía y después se revoca: sin consentimiento, el servidor descarta el evento.
    await enviarTelemetria().catch(() => {});
    await consentirCamara(false).catch(() => {});
    return SIN_CAMARA;
  }
}

// El servidor arranca el reloj con la primera decisión sobre la cámara. Si esa llamada falló (red,
// 409…), la sesión sigue `camara_pendiente` y no habría reloj visible: se decide «sin cámara» y se
// vuelve a preguntar. Se mira `camara_pendiente`, no `segundos_restantes === null`, porque sin
// límite de tiempo ese null es normal y revocaría una cámara que sí se activó.
async function tiempoTrasCamara() {
  let r = await llamar("GET", `/sesiones/${sesion}/estado`);
  if (r.camara_pendiente) {
    await consentirCamara(false).catch(() => {});
    r = await llamar("GET", `/sesiones/${sesion}/estado`);
  }
  return r.segundos_restantes;
}

async function apagarCamara() {
  if (!camara) return;
  registrarEpisodios(camara.apagar());
  camara = null;
  $("camara").hidden = true;
  registrarTelemetria("camara", { estado: "apagada" });
  await enviarTelemetria().catch(() => {});
  await consentirCamara(false).catch(() => {}); // revoca: los eventos posteriores se descartan
}

// Los dos botones de activar dependen de la casilla; mientras se decide, los tres se bloquean.
function bloquearCamara(todos) {
  $("btn-sin-camara").disabled = todos;
  $("btn-camara-rostros").disabled = $("btn-camara-orientacion").disabled =
    todos || !$("consentimiento-camara").checked;
}

async function elegirNivel(nivel) {
  if (!$("consentimiento-camara").checked || !decidirCamara) return;
  bloquearCamara(true);
  estado("Activando la cámara…");
  const aviso = await activarCamara(nivel);
  bloquearCamara(false);
  decidirCamara(aviso);
  decidirCamara = null;
}

$("consentimiento-camara").addEventListener("change", () => bloquearCamara(false));
$("form-camara").addEventListener("submit", (ev) => ev.preventDefault());
$("btn-camara-rostros").addEventListener("click", () => elegirNivel("rostros"));
$("btn-camara-orientacion").addEventListener("click", () => elegirNivel("orientacion"));
$("btn-sin-camara").addEventListener("click", async () => {
  if (!decidirCamara) return;
  bloquearCamara(true);
  await consentirCamara(false).catch(() => {});
  bloquearCamara(false);
  decidirCamara(null);
  decidirCamara = null;
});
$("btn-apagar-camara").addEventListener("click", async () => {
  await apagarCamara();
  estado("Cámara apagada. Sigues sin ella, sin ningún cambio en tu evaluación.");
});

// --- Editor de texto -----------------------------------------------------------------------

async function crearEditor(contenedor, inicial, alCambiar) {
  contenedor.replaceChildren();
  const area = document.createElement("textarea");
  area.className = "editor-simple";
  area.spellcheck = false;
  area.setAttribute("aria-label", "Código de solution.py");
  area.value = inicial;
  area.addEventListener("input", alCambiar);
  contenedor.append(area);
  return {
    valor: () => area.value,
    insertar(texto) {
      area.setRangeText(texto, area.selectionStart, area.selectionEnd, "end");
    },
    fijar(texto) {
      area.value = texto; // programático: no dispara `input` ni el autoguardado
    },
    bloquear(si) {
      area.readOnly = si; // mientras viaja el PUT "ia": lo tecleado no se mezcla con lo insertado
    },
  };
}

// --- Guardado: lo escrito a mano ("escrito") y lo pegado desde el chat ("ia") ----------------

let editor = null;
let pendiente = null; // temporizador del autoguardado
let ediciones = 0; // cuenta cada tecla; `guardadas` es la que el servidor ya confirmó
let guardadas = 0;
let guardando = null; // PUT en vuelo: un segundo guardado lo espera en vez de duplicarlo
let reintentarGuardado = false; // el último PUT cayó por red o 5xx: el intervalo de 10 s reintenta
const NO_GUARDADO = "No pudimos guardar tu último cambio: sigue solo en el editor. " +
  "Lo reintentamos solo; no cierres esta página.";

// Con un cambio sin guardar, cerrar o recargar la página pide confirmación.
window.addEventListener("beforeunload", (ev) => {
  if (sesion && capturar && ediciones !== guardadas) ev.preventDefault();
});

function programarGuardado() {
  $("guardado").textContent = "sin guardar";
  ediciones += 1;
  clearTimeout(pendiente);
  // Guardado de fondo: si falla, el aviso queda bajo la barra sin quitarle el foco al editor.
  pendiente = setTimeout(() => void guardarEscrito().catch(() => {}), GUARDADO_MS);
}

// La edición sigue pendiente hasta que el PUT responde bien: si falla, Entregar, Correr tests,
// Insertar y el chat la vuelven a mandar y no siguen sin ella (QA P6.3, B1).
async function guardarEscrito() {
  await enviarTelemetria().catch(() => {});
  while (guardando) await guardando.catch(() => {});
  clearTimeout(pendiente);
  pendiente = null;
  if (ediciones === guardadas) return;
  const version = ediciones;
  guardando = llamar("PUT", `/sesiones/${sesion}/codigo`, { codigo: editor.valor(), origen: "escrito" });
  try {
    await guardando;
  } catch (e) {
    $("guardado").textContent = "sin guardar";
    reintentarGuardado = Boolean(e.red || e.status >= 500);
    // llamar() ya mostró y enfocó el aviso de red: solo se precisa el texto (role=alert lo lee).
    if (reintentarGuardado) $("error").textContent = NO_GUARDADO;
    throw e;
  } finally {
    guardando = null;
  }
  reintentarGuardado = false;
  if ($("error").textContent === NO_GUARDADO) error(""); // el aviso ya no es cierto
  guardadas = Math.max(guardadas, version); // si llegó otra edición en vuelo, esa sigue pendiente
  if (ediciones === guardadas) $("guardado").textContent = "guardado";
}

async function insertarDesdeIA(codigo) {
  await enviarTelemetria().catch(() => {});
  // Primero se guarda lo escrito a mano, para que el cambio pegado quede aislado en el log.
  await guardarEscrito();
  const antes = editor.valor();
  const edicionesAntes = ediciones;
  editor.insertar(codigo);
  editor.bloquear?.(true);
  try {
    await llamar("PUT", `/sesiones/${sesion}/codigo`, { codigo: editor.valor(), origen: "ia" });
  } catch (e) {
    // Sin el PUT, lo insertado no está en el log: se quita, o el próximo guardado lo registraría
    // como escrito a mano. Reintentar «Insertar» lo vuelve a poner una sola vez. Si aun así hubo
    // tecleo en vuelo, no se toca el editor: perder lo escrito es peor que un log impreciso.
    if (ediciones === edicionesAntes) editor.fijar(antes);
    throw e;
  } finally {
    editor.bloquear?.(false);
  }
  if (ediciones === guardadas) $("guardado").textContent = "guardado (insertado desde la IA)";
}

// --- Chat con el asistente (A3) --------------------------------------------------------------

// Parte la respuesta en texto y bloques de código. Todo se inserta como texto, nunca como HTML.
function partes(texto) {
  const out = [];
  const re = /```[\w-]*\n([\s\S]*?)```/g;
  let ultimo = 0;
  for (const m of texto.matchAll(re)) {
    if (m.index > ultimo) out.push({ tipo: "texto", valor: texto.slice(ultimo, m.index) });
    out.push({ tipo: "codigo", valor: m[1] });
    ultimo = m.index + m[0].length;
  }
  if (ultimo < texto.length) out.push({ tipo: "texto", valor: texto.slice(ultimo) });
  return out;
}

let codigosChat = 0; // numera los bloques de código del chat para que su aria-label no se repita

// `decidida`: al retomar, la sugerencia ya se insertó o descartó; sus botones van deshabilitados
// para no registrar otra decisión (un "reject" repetido inflaría la tasa de rechazo de S2).
function agregarMensaje(autor, texto, decidida = false) {
  const li = document.createElement("li");
  li.className = `mensaje ${autor}`;
  const quien = document.createElement("strong");
  quien.textContent = autor === "yo" ? "Tú" : "Asistente";
  li.append(quien);
  for (const p of partes(texto)) {
    if (p.tipo === "texto") {
      const valor = p.valor.trim();
      if (!valor) continue;
      const div = document.createElement("div");
      div.className = "texto";
      // `así` va como <code>, armado con textContent: nunca se interpreta como HTML.
      valor.split(/`([^`\n]+)`/).forEach((trozo, i) => {
        if (i % 2 === 0) return void div.append(trozo);
        const code = document.createElement("code");
        code.textContent = trozo;
        div.append(code);
      });
      li.append(div);
      continue;
    }
    const pre = document.createElement("pre");
    pre.textContent = p.valor;
    const deQuien = autor === "ia" ? "del asistente" : "de tu mensaje";
    regionDesplazable(pre, `Código ${deQuien} ${++codigosChat}`); // única: landmark-unique
    li.append(pre);
    if (autor === "ia") {
      const acciones = document.createElement("div");
      acciones.className = "acciones";
      const insertar = document.createElement("button");
      insertar.textContent = "Insertar en el editor";
      const descartar = document.createElement("button");
      descartar.textContent = "Descartar";
      insertar.disabled = descartar.disabled = decidida;
      // Una sola decisión por sugerencia: mientras se guarda una, la otra queda deshabilitada.
      insertar.onclick = async () => {
        descartar.disabled = true;
        const hecho = await ocupado(insertar, "Insertando…", () => insertarDesdeIA(p.valor));
        insertar.disabled = descartar.disabled = hecho;
        if (hecho) insertar.textContent = "Insertado";
      };
      descartar.onclick = async () => {
        insertar.disabled = true;
        const hecho = await ocupado(descartar, "Descartando…",
                                    () => llamar("POST", `/sesiones/${sesion}/sugerencia/rechazar`));
        insertar.disabled = descartar.disabled = hecho;
        if (hecho) descartar.textContent = "Descartado";
      };
      acciones.append(insertar, descartar);
      li.append(acciones);
    }
  }
  $("mensajes").append(li);
  li.scrollIntoView({ block: "end" });
}

// --- Exploración de la API de pruebas (modo "API viva") --------------------------------------

function parametros(query) {
  // Los valores solo con dígitos van como número (p. ej. limit=100), igual que el cliente real.
  const out = {};
  for (const [k, v] of new URLSearchParams(query)) out[k] = /^\d+$/.test(v) ? Number(v) : v;
  return out;
}

// --- Tiempo del ejercicio --------------------------------------------------------------------
// El servidor manda: al vencer entrega solo con lo último guardado. El reloj local solo muestra
// la cuenta y, al llegar a cero, guarda lo pendiente y pregunta al servidor en qué fase va.

let fin = null; // instante local (ms) en que vence el ejercicio
let reloj = null;
let avisado = false; // «Quedan n minutos» se anuncia una sola vez

function iniciarReloj(segundos) {
  detenerReloj();
  if (segundos === null || segundos === undefined) return;
  fin = Date.now() + segundos * 1000;
  $("tiempo").hidden = false;
  reloj = setInterval(tic, 1000);
  void tic();
}

function detenerReloj() {
  clearInterval(reloj);
  reloj = null;
  $("tiempo").hidden = true;
  $("aviso-tiempo").textContent = "";
}

async function tic() {
  const restante = Math.max(0, Math.ceil((fin - Date.now()) / 1000));
  const min = Math.floor(restante / 60);
  $("tiempo").textContent = `Tiempo restante ${min}:${String(restante % 60).padStart(2, "0")}`;
  const poco = restante <= 300;
  $("tiempo").classList.toggle("alerta", poco);
  if (poco && restante > 0 && !avisado) {
    avisado = true;
    const minutos = Math.ceil(restante / 60);
    // Región propia: en el mismo tick, `estado` puede traer el aviso de la cámara (QA P6.3, B3).
    $("aviso-tiempo").textContent = minutos === 1 ? "Queda 1 minuto" : `Quedan ${minutos} minutos`;
  }
  if (restante > 0 || reloj === null) return;
  detenerReloj();
  try {
    await guardarEscrito();
  } catch {
    /* si ya venció en el servidor, vale lo último guardado */
  }
  const perdido = ediciones !== guardadas;
  const r = await consultarFase().catch(() => null);
  if (!r) return; // fallo definitivo (403/404): su aviso ya está en pantalla
  if (r.fase === "ejercicio") iniciarReloj(r.segundos_restantes); // el reloj local se adelantó
  else siguientePregunta(r.pregunta);
  if (perdido && r.fase !== "ejercicio") {
    error("Se acabó el tiempo y tu último cambio no alcanzó a guardarse: se evalúa lo último guardado.");
  }
}

// Al vencer, la fase la decide el servidor: ante red caída o 5xx se vuelve a preguntar.
async function consultarFase() {
  for (;;) {
    try {
      return await llamar("GET", `/sesiones/${sesion}/estado`);
    } catch (e) {
      if (!(e.red || e.status >= 500)) throw e;
      $("error").textContent = "No pudimos conectar con el servidor; reintentamos en unos segundos.";
      await new Promise((r) => setTimeout(r, 5000));
    }
  }
}

// --- Flujo -----------------------------------------------------------------------------------

// Enunciado propio: único contenido que pasa por marked + innerHTML. Cada bloque de código y cada
// tabla con scroll horizontal se puede enfocar con el teclado (axe scrollable-region-focusable).
function pintarEnunciado(md) {
  const el = $("enunciado");
  if (!window.marked) return void (el.textContent = md);
  el.innerHTML = window.marked.parse(md);
  for (const pre of el.querySelectorAll("pre")) regionDesplazable(pre, "Código del enunciado");
  for (const [i, tabla] of [...el.querySelectorAll("table")].entries()) {
    const caja = document.createElement("div");
    caja.className = "desplazable";
    tabla.replaceWith(caja);
    caja.append(tabla);
    const columnas = [...tabla.querySelectorAll("th")].map((th) => th.textContent.trim()).join(", ");
    regionDesplazable(caja, `Tabla ${i + 1}: ${columnas || "del enunciado"}`); // única: landmark-unique
  }
}

function regionDesplazable(el, etiqueta) {
  el.tabIndex = 0;
  el.setAttribute("role", "region");
  el.setAttribute("aria-label", etiqueta);
}

const MAX_BYTES_CV = 5_000_000; // el mismo tope que el servidor (api/cv_archivo.py)
const MAX_CHARS_CV = 50_000; // el mismo tope que el servidor (api/sessions.py, `cv`)

function base64(archivo) {
  return new Promise((resolver, rechazar) => {
    const lector = new FileReader();
    lector.onload = () => resolver(lector.result.split(",", 2)[1]); // sin "data:…;base64,"
    lector.onerror = () => rechazar(lector.error);
    lector.readAsDataURL(archivo);
  });
}

$("form-inicio").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  await ocupado($("btn-empezar"), "Preparando…", async () => {
    if (sessionStorage.getItem(CLAVE_SESION)) {
      // Otra sesión pisaría el único token de la guardada (se muestra una sola vez).
      error("Ya tienes una sesión guardada en este navegador: pulsa Reintentar para retomarla.");
      return;
    }
    const demografia = {};
    if ($("genero").value) demografia.gender = $("genero").value;
    if ($("origen").value) demografia.surname_origin = $("origen").value;
    const archivo = $("cv-archivo").files[0];
    if (!archivo && !$("cv").value.trim()) {
      error("Sube tu CV o pega su texto.");
      return;
    }
    if (archivo && archivo.size > MAX_BYTES_CV) {
      error(CV_PESADO);
      return;
    }
    // En puntos de código, como cuenta Python (`max_length`), no en unidades UTF-16.
    if (!archivo && [...$("cv").value].length > MAX_CHARS_CV) {
      error(CV_LARGO);
      return;
    }
    const r = await llamar("POST", "/sesiones", {
      // El archivo va en base64 y el servidor solo extrae su texto: no lo guarda.
      ...(archivo ? { cv_archivo: await base64(archivo) } : { cv: $("cv").value }),
      consentimiento: $("consentimiento").checked,
      demografia: Object.keys(demografia).length ? demografia : null,
      vacante_id: $("vacante").value || null,
    });
    sesion = r.session_id;
    tokenSesion = r.token;
    capturar = true;
    sessionStorage.setItem(CLAVE_SESION, JSON.stringify({ session_id: sesion, token: tokenSesion }));
    $("cv").value = ""; // el CV no se queda en la página
    $("cv-archivo").value = "";

    pintarEnunciado(r.enunciado);

    editor = await crearEditor($("editor"), r.codigo_inicial, programarGuardado);
    await prepararExploracion();
    const aviso = r.camara_ofrecida ? await ofrecerCamara() : null;
    // Con la cámara ofrecida, el servidor arranca el reloj al decidir: se pide el tiempo de nuevo.
    const segundos = r.camara_ofrecida ? await tiempoTrasCamara() : r.segundos_restantes;
    mostrar("pantalla-trabajo");
    estado(aviso ?? "Ejercicio en curso");
    iniciarReloj(segundos);
  });
});

$("form-chat").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const texto = $("prompt").value.trim();
  if (!texto) return;
  await ocupado($("btn-enviar-chat"), "Enviando…", async () => {
    await guardarEscrito(); // el asistente ve el código actual
    agregarMensaje("yo", texto);
    $("prompt").value = "";
    const espera = document.createElement("li");
    espera.className = "mensaje ia pensando";
    espera.textContent = "El asistente está pensando…";
    $("mensajes").append(espera);
    try {
      const r = await llamar("POST", `/sesiones/${sesion}/asistente`, { texto });
      agregarMensaje("ia", r.texto);
    } catch (e) {
      $("prompt").value = texto; // la pregunta no se pierde: se puede reenviar
      throw e;
    } finally {
      espera.remove();
    }
  });
});

$("prompt").addEventListener("keydown", (ev) => {
  if (ev.key === "Enter" && (ev.ctrlKey || ev.metaKey)) $("form-chat").requestSubmit();
});

$("btn-tests").addEventListener("click", async () => {
  await ocupado($("btn-tests"), "Corriendo tests…", async () => {
    await guardarEscrito();
    const r = await llamar("POST", `/sesiones/${sesion}/tests`);
    const out = $("resultado-tests");
    out.hidden = false;
    // Primero qué pasó y qué hacer, en claro; el detalle técnico va debajo.
    out.textContent = (r.invalid_reason
      ? "Tu código no se pudo ejecutar. Revisa la sintaxis o la sangría de lo último que cambiaste."
      : `Pasan ${r.pasados} de ${r.total} tests públicos.` +
        (r.total && r.pasados === r.total ? "\n✓ Pasan todos los tests públicos (hay más tests ocultos)." : "")) +
      (r.fallidos.length ? `\nFallan:\n  ${r.fallidos.join("\n  ")}` : "") +
      (r.primer_fallo ? `\n\nPrimer fallo:\n${r.primer_fallo}` : "") +
      (r.invalid_reason ? `\n\nDetalle técnico: ${r.invalid_reason}` : "");
  });
});

// El panel arranca con la ruta del ejercicio asignado (exercise.json "exploracion").
async function prepararExploracion() {
  const { modo, exploracion } = await llamar("GET", `/sesiones/${sesion}/ejercicio`);
  $("explorar").hidden = modo !== "api_viva";
  const [ruta, params = ""] = (exploracion || "").split("?");
  $("ruta").value = ruta;
  $("params").value = params;
}

$("form-explorar").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  await ocupado($("btn-explorar"), "Enviando…", explorar);
});

async function explorar() {
  const r = await llamar("POST", `/sesiones/${sesion}/explorar`, {
    ruta: $("ruta").value.trim(),
    params: parametros($("params").value.trim()),
  });
  const headers = Object.entries(r.headers).map(([k, v]) => `  ${k}: ${v}`).join("\n");
  const previo = $("salida-explorar").textContent;
  $("salida-explorar").textContent =
    `GET ${$("ruta").value}?${$("params").value}\n  status: ${r.status}\n` +
    (headers ? `${headers}\n` : "") + JSON.stringify(r.cuerpo, null, 2) +
    (previo ? `\n\n${previo}` : "");
}

$("btn-entregar").addEventListener("click", async () => {
  if ($("btn-entregar").disabled) return;
  if (!confirm("Al entregar, tu código queda congelado y pasas a la entrevista. ¿Entregar?")) return;
  await ocupado($("btn-entregar"), "Entregando…", async () => {
    if (camara) registrarEpisodios(camara.cerrar());
    await enviarTelemetria().catch(() => {});
    await guardarEscrito();
    const r = await llamar("POST", `/sesiones/${sesion}/entregar`);
    siguientePregunta(r.pregunta);
  });
});

let numeroPregunta = 0; // null al retomar: no se sabe cuántas respondió antes

function siguientePregunta(pregunta, retomada = false) {
  detenerReloj(); // la entrevista no tiene límite de tiempo
  // Fuera del ejercicio ya no hay código que guardar: el reintento recibiría 409 y pisaría el
  // aviso de «no alcanzó a guardarse», y beforeunload pediría confirmar sin motivo.
  reintentarGuardado = false;
  guardadas = ediciones;
  if (pregunta === null) {
    if (camara) camara.apagar(); // la sesión terminó: ya no admite telemetría
    camara = null;
    $("camara").hidden = true;
    capturar = false;
    salidas.clear();
    mostrar("pantalla-fin");
    estado("Sesión terminada");
    return;
  }
  if (retomada) numeroPregunta = null;
  else if (numeroPregunta !== null) numeroPregunta += 1;
  $("progreso").textContent = numeroPregunta ? `Pregunta ${numeroPregunta} · sin límite de tiempo`
                                             : "Sin límite de tiempo";
  $("pregunta").textContent = pregunta;
  $("respuesta").value = "";
  mostrar("pantalla-entrevista");
  estado("Entrevista");
  $("respuesta").focus();
}

async function retomarSesion() {
  const guardada = sessionStorage.getItem(CLAVE_SESION);
  if (!guardada) return;
  try {
    ({ session_id: sesion, token: tokenSesion } = JSON.parse(guardada));
    const r = await llamar("GET", `/sesiones/${sesion}/estado`);
    if (r.fase === "terminada") {
      mostrar("pantalla-fin");
      estado("Sesión terminada");
      return;
    }
    capturar = true;
    if (!r.enunciado || r.codigo === null) throw new Error("La sesión guardada no se puede retomar");
    pintarEnunciado(r.enunciado);
    editor = await crearEditor($("editor"), r.codigo, programarGuardado);
    await prepararExploracion();
    for (const mensaje of r.chat) agregarMensaje(mensaje.autor, mensaje.texto, mensaje.decidida === true);
    if (r.fase === "entrevista") siguientePregunta(r.pregunta, true);
    else {
      // Recargó en la pantalla de la cámara: no se reenciende; cuenta como «sin cámara» y el reloj
      // empieza ahora (o cuando venció la espera máxima del servidor).
      const segundos = r.camara_pendiente ? await tiempoTrasCamara() : r.segundos_restantes;
      mostrar("pantalla-trabajo");
      estado("Ejercicio retomado");
      iniciarReloj(segundos);
    }
  } catch (e) {
    // El token se muestra una sola vez: solo se conserva ante un fallo transitorio (red caída o
    // 5xx), con un botón para reintentar. 403/404/otros 4xx, un guardado corrupto o una sesión
    // que no se puede retomar son definitivos y lo limpian.
    if (!(e.red || e.status >= 500)) {
      sessionStorage.removeItem(CLAVE_SESION);
      sesion = tokenSesion = null;
      error(`No se pudo retomar la sesión: ${e.message}`);
      return;
    }
    error("No se pudo conectar con el servidor. Tu sesión sigue guardada en este navegador: " +
          "pulsa Reintentar y no empieces una nueva.");
    const reintentar = document.createElement("button");
    reintentar.textContent = "Reintentar";
    reintentar.addEventListener("click", () => void retomarSesion());
    $("error").append(reintentar);
  }
}

// Las vacantes llegan solo con id y título; ?vacante=VAC-00X deja una elegida de antemano.
async function cargarVacantes() {
  const elegida = new URLSearchParams(location.search).get("vacante");
  for (const v of await llamar("GET", "/vacantes")) {
    $("vacante").add(new Option(v.titulo, v.id, false, v.id === elegida));
  }
}

void cargarVacantes();
void retomarSesion();

$("form-respuesta").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  // Un doble clic mandaba la misma respuesta a dos preguntas: el botón se bloquea hasta la siguiente.
  await ocupado($("btn-responder"), "Guardando respuesta…", async () => {
    await enviarTelemetria().catch(() => {});
    const r = await llamar("POST", `/sesiones/${sesion}/respuestas`, { texto: $("respuesta").value })
      .catch((e) => {
        if (e.red || e.status >= 500) {
          $("error").textContent = "No pudimos enviar tu respuesta: sigue en el campo. " +
            "Revisa tu conexión e intenta de nuevo.";
        }
        throw e;
      });
    siguientePregunta(r.pregunta);
  });
});

window.addEventListener("unhandledrejection", (ev) => {
  if (!$("error").textContent) error(String(ev.reason?.message ?? ev.reason));
});
