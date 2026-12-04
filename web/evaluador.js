// Panel del evaluador. Todo texto de la sesión (motivos, respuestas, explicación) entra con
// textContent: la explicación cita al candidato y nunca pasa por marked ni innerHTML (GOTCHAS).
const elemento = (id) => document.getElementById(id);
async function api(ruta, method = "GET", cuerpo = undefined) {
  const r = await fetch(`/evaluador${ruta}`, {
    method,
    headers: { "X-Evaluador-Clave": elemento("clave").value,
               ...(cuerpo ? { "Content-Type": "application/json" } : {}) },
    body: cuerpo ? JSON.stringify(cuerpo) : undefined,
  });
  if (r.status === 204) return null;
  const data = await r.json();
  if (!r.ok) {
    throw Object.assign(new Error(typeof data.detail === "string" ? data.detail : `Error ${r.status}`),
                        { status: r.status });
  }
  return data;
}
function avisar(texto, esError = false) {
  const el = elemento("estado");
  el.className = esError ? "error" : "estado";
  el.setAttribute("role", esError ? "alert" : "status");
  el.textContent = texto;
}
// E5: un solo envío por botón y, si falla, el panel no queda con datos de otra sesión.
async function accion(fn, botones = []) {
  if (botones.some((b) => b.disabled)) return;
  for (const b of botones) b.disabled = true;
  avisar("Procesando…");
  try {
    await fn();
    avisar("");
  } catch (e) {
    limpiarDetalle();
    elemento("detalle").hidden = true;
    if (e.status === 403) claveIncorrecta();
    else avisar(e.message, true);
  } finally {
    for (const b of botones) b.disabled = false;
  }
}
// Cualquier 403 (al listar o en una acción de una fila): el aviso va junto al campo de la clave.
function claveIncorrecta() {
  avisar("");
  elemento("error-clave").hidden = false;
  elemento("clave").setAttribute("aria-invalid", "true");
  elemento("sesiones").replaceChildren();
  elemento("clave").focus();
}
// P1.15: s2 null con uso_ia false = el candidato no usó la IA; S2 no aplica (no es 0). S2 no entra
// en el puntaje (P común, P1.26) y se muestra aparte. Vale
// para el resultado de cerrar (s2 arriba) y para el registro de revisar (senales.s2).
const NO_APLICA = "no aplica (no usó IA)";
const sinS2 = (o) => (o && o.s2 === null && o.uso_ia === false ? { ...o, s2: NO_APLICA } : o);
function vista(data) {
  const v = sinS2(data);
  return v && v.senales ? { ...v, senales: sinS2(v.senales) } : v;
}

const FASES = { inicio: "Sin empezar", ejercicio: "En el ejercicio", entrevista: "En la entrevista",
                terminada: "Terminada" };
const numero = (x) => x.toLocaleString("es", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const corto = (id) => `#${id.slice(0, 6)}`;
const hora = (iso) => new Date(iso).toLocaleString("es-PE", {
  timeZone: "America/Lima", day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit" });
function crear(tipo, texto, clase) {
  const el = document.createElement(tipo);
  if (texto) el.textContent = texto;
  if (clase) el.className = clase;
  return el;
}

function limpiarDetalle() {
  for (const id of ["aviso", "tarjetas", "caja-explicacion", "registro", "form-revision", "estado-revision"]) {
    elemento(id).hidden = true;
  }
  elemento("resultado").textContent = "";
  elemento("explicacion").replaceChildren();
  enRevision = null;
}

// E2: el porqué de la revisión humana, arriba. Sale de la lista recién pedida (motivos_revision),
// igual para Revisar, Cerrar y Explicación. CV-F3 (L7): si llegó integridad.alertas, cada alerta
// va con sus notas debajo; los motivos que no son de integridad (juez, A1, S1 = 0) siguen igual.
const etiqueta = (a) => `${a.motivo} (${a.regla.split("_", 1)[0]})`; // como _motivos_revision
function itemAlerta(a) {
  const li = crear("li", etiqueta(a));
  for (const nota of a.notas ?? []) li.append(crear("br"), crear("small", nota));
  return li;
}
function pintarAviso(s, integridad) {
  elemento("aviso").hidden = !s.revision_humana;
  const alertas = integridad?.alertas;
  const deAlerta = new Set((alertas ?? []).flatMap((a) => [a.motivo, etiqueta(a)]));
  elemento("motivos").replaceChildren(...(alertas ?? []).map(itemAlerta),
    ...s.motivos_revision.filter((m) => !deAlerta.has(m)).map((m) => crear("li", m)));
  const revision = integridad?.revision;
  elemento("estado-revision").hidden = !revision;
  if (revision) {
    elemento("estado-revision").textContent =
      `Ya revisada: ${revision.decision}${revision.nota ? ` · «${revision.nota}»` : ""}` +
      (integridad.revisiones?.length > 1 ? ` · ${integridad.revisiones.length} revisiones en el registro` : "");
  }
}

// Contexto que no pide revisión: clave de integridad.contexto -> título.
const CONTEXTO = [["r7_rostro_ausente", "Sin rostro"],
                  ["r9_cabeza_girada", "Cabeza girada lejos de la pantalla"],
                  ["r10_mirada_fuera", "Mirada fuera de la pantalla"]];
// E3 (P1.26): P común (S1 + S3) grande, S2 aparte y las alertas. Sin nota, se dice por qué.
function pintarPuntaje(s, p, integridad) {
  elemento("tarjetas").hidden = false;
  const conNota = p && p.puntaje !== null && p.puntaje !== undefined;
  elemento("p-comun").textContent = conNota ? numero(p.puntaje) : "Sin nota";
  elemento("p-desglose").textContent = conNota
    ? `S1 ${numero(p.s1)} · S3 ${numero(p.s3)} · ordena a todos`
    : s.fase === "terminada" ? "Pulsa «Cerrar y puntuar»." : "La sesión todavía no termina.";
  const sinIA = conNota && p.s2 === null && p.uso_ia === false;
  elemento("s2").textContent = !conNota ? "—" : sinIA ? "No usó IA" : p.s2 === null ? "—" : numero(p.s2);
  elemento("s2-nota").textContent = sinIA ? "No aplica (no es 0)." : "No entra en el P común.";
  elemento("alertas-valor").textContent = s.revision_humana ? "Revisión humana" : "Ninguna";
  const nota = elemento("alertas-nota");
  nota.replaceChildren();
  if (s.revision_humana) {
    const ver = crear("a", s.revisada ? "Ya revisada · ver motivo" : "Ver motivo");
    ver.href = "#aviso";
    nota.append(ver);
  }
  // Contexto que no pide revisión (R7; R9 y R10 desde el 21/11): sin la clave, no se muestra nada.
  let encabezado = false;
  for (const [clave, titulo] of CONTEXTO) {
    const c = integridad?.contexto?.[clave];
    if (!c) continue;
    if (!encabezado) {
      if (nota.childNodes.length) nota.append(crear("br"));
      nota.append(crear("span", "Contexto (no pide revisión):"));
      encabezado = true;
    }
    const seg = Number(c.segundos).toLocaleString("es", { maximumFractionDigits: 1 });
    nota.append(crear("br"), crear("strong", `${titulo}:`),
                ` ${c.episodios} episodio${c.episodios === 1 ? "" : "s"}, ${seg} s.`);
    if (c.nota) nota.append(crear("br"), crear("small", c.nota));
  }
}

// F2: render mínimo del markdown de explicacion.py (títulos, tablas, citas, listas y párrafos).
// Solo textContent: la explicación cita respuestas del candidato; nunca marked ni innerHTML.
function pintarMarkdown(contenedor, md) {
  const limpio = (t) => t.replace(/\*\*|`/g, "").replace(/^_(.*)_$/, "$1");
  const bloques = [];
  let tabla = null;
  let tablas = 0;
  let parrafo = [];
  const cerrarParrafo = () => {
    if (parrafo.length) bloques.push(crear("p", limpio(parrafo.join(" "))));
    parrafo = [];
  };
  for (const linea of md.split("\n")) {
    const t = linea.trim();
    if (t.startsWith("|")) {
      cerrarParrafo();
      const celdas = t.replace(/^\||\|$/g, "").split("|").map((c) => limpio(c.trim()));
      if (celdas.every((c) => /^:?-+:?$/.test(c))) continue; // la fila |---|---|
      const tr = crear("tr");
      tr.append(...celdas.map((c) => crear(tabla ? "td" : "th", c)));
      if (!tabla) {
        // La tabla va en una caja con scroll propio, enfocable con el teclado (axe
        // scrollable-region-focusable); la etiqueta, numerada para que sea única (landmark-unique),
        // nombra sus columnas.
        const caja = crear("div", "", "desplazable");
        caja.tabIndex = 0;
        caja.setAttribute("role", "region");
        caja.setAttribute("aria-label", `Tabla ${++tablas}: ${celdas.join(", ")}`);
        caja.append(tabla = crear("table"));
        bloques.push(caja);
      }
      tabla.append(tr);
      continue;
    }
    tabla = null;
    const titulo = /^(#{1,4})\s+(.*)$/.exec(t);
    if (titulo) {
      cerrarParrafo();
      bloques.push(crear(titulo[1].length === 1 ? "h3" : "h4", limpio(titulo[2])));
    } else if (t.startsWith(">")) {
      cerrarParrafo();
      bloques.push(crear("blockquote", limpio(t.replace(/^>\s?/, ""))));
    } else if (/^[-*] /.test(t)) {
      cerrarParrafo();
      bloques.push(crear("p", `• ${limpio(t.slice(2))}`, "item"));
    } else if (!t) {
      cerrarParrafo();
    } else {
      parrafo.push(t);
    }
  }
  cerrarParrafo();
  contenedor.replaceChildren(...bloques);
}

function mostrarDetalle(s, { json, puntaje, integridad, texto } = {}) {
  limpiarDetalle();
  // El aviso se decide con lo último del servidor: la lista recién pedida y, si llegó, el detalle.
  if (integridad?.revision_humana && !s.revision_humana) {
    s = { ...s, revision_humana: true, motivos_revision: integridad.alertas.map((a) => a.motivo) };
  }
  elemento("detalle").hidden = false;
  elemento("t-detalle").textContent = `Sesión ${corto(s.session_id)} · ${FASES[s.fase] ?? s.fase}`;
  pintarAviso(s, integridad);
  if (puntaje !== undefined) pintarPuntaje(s, puntaje, integridad);
  if (texto) {
    elemento("caja-explicacion").hidden = false;
    pintarMarkdown(elemento("explicacion"), texto);
  }
  if (json) {
    elemento("registro").hidden = false;
    elemento("resultado").textContent = JSON.stringify(vista(json), null, 2);
  }
  // Revisar: si hay alertas, se pueden descartar o confirmar (C3), sin tocar el puntaje.
  enRevision = integridad?.alertas?.length ? s.session_id : null;
  elemento("form-revision").hidden = enRevision === null;
  elemento("t-detalle").focus();
}

// La fila de la lista puede ser vieja: cada acción vuelve a pedir la lista y el detalle.
async function detalle(s) {
  const fresca = (await listar()).find((x) => x.session_id === s.session_id) ?? s;
  const data = await api(`/sesiones/${encodeURIComponent(s.session_id)}`);
  const sen = data.senales;
  return { s: fresca, json: data, integridad: data.integridad,
           puntaje: sen ? { ...sen, puntaje: data.puntaje_final } : null };
}

const ACCIONES = {
  async Revisar(s) {
    const d = await detalle(s);
    mostrarDetalle(d.s, d);
  },
  async "Cerrar y puntuar"(s) {
    const data = await api(`/sesiones/${encodeURIComponent(s.session_id)}/cerrar`, "POST");
    const d = await detalle(s);
    mostrarDetalle(d.s, { ...d, json: data, puntaje: data });
  },
  // F2: la explicación va debajo de las tarjetas (P común, S2 y alertas), no en su lugar.
  async "Explicación"(s) {
    const data = await api(`/sesiones/${encodeURIComponent(s.session_id)}/explicacion`);
    const d = await detalle(s);
    mostrarDetalle(d.s, { ...d, texto: data.markdown });
  },
};

function fila(s) {
  const li = crear("li", "", "sesion");
  const datos = crear("div", "", "datos");
  const linea = crear("div");
  if (s.revision_humana) linea.append(crear("span", "Revisión humana", "insignia"), " ");
  const id = crear("strong", corto(s.session_id));
  id.title = s.session_id;
  linea.append(id, ` · ${FASES[s.fase] ?? s.fase} · ${s.ejercicio ?? "sin ejercicio"}` +
                   (s.iniciada ? ` · ${hora(s.iniciada)}` : "") +
                   (s.revision_humana && s.revisada ? " · alertas revisadas" : ""));
  datos.append(linea);
  if (s.motivos_revision.length) {
    const motivo = crear("p", s.motivos_revision.join(" · "), "motivo");
    motivo.title = motivo.textContent;
    datos.append(motivo);
  }
  const botones = crear("div", "", "botones");
  for (const nombre of Object.keys(ACCIONES)) {
    const b = crear("button", nombre);
    b.type = "button";
    if (nombre === "Cerrar y puntuar") b.disabled = s.cerrada || s.fase !== "terminada";
    if (nombre === "Explicación" && !s.cerrada) {
      b.disabled = true;
      b.title = "Primero cierra y puntúa la sesión";
    }
    b.addEventListener("click", () => accion(() => ACCIONES[nombre](s), [b]));
    botones.append(b);
  }
  li.append(datos, botones);
  return li;
}

async function listar() {
  const sesiones = await api("/sesiones");
  elemento("error-clave").hidden = true;
  elemento("clave").removeAttribute("aria-invalid");
  // Primero las que piden revisión; después, las más recientes; las sin empezar, al final.
  sesiones.sort((a, b) => (b.revision_humana - a.revision_humana) || (!a.iniciada - !b.iniciada) ||
                          String(b.iniciada).localeCompare(String(a.iniciada)));
  elemento("sesiones").replaceChildren(...(sesiones.length ? sesiones.map(fila)
    : [crear("li", "Todavía no hay sesiones. Abre el candidato en otra pestaña para crear una.", "sutil")]));
  return sesiones;
}

let enRevision = null;
elemento("form-revision").addEventListener("submit", (e) => {
  e.preventDefault();
  const decision = e.submitter?.value;
  if (!enRevision || !decision) return;
  const sid = enRevision;
  void accion(async () => {
    await api(`/sesiones/${encodeURIComponent(sid)}/integridad/revision`, "POST",
              { decision, nota: elemento("nota-revision").value });
    elemento("nota-revision").value = "";
    await ACCIONES.Revisar({ session_id: sid });
  }, [...e.target.querySelectorAll("button")]); // los dos: una sola decisión en vuelo
});
elemento("acceso").addEventListener("submit", (e) => {
  e.preventDefault(); void accion(listar, [elemento("btn-listar")]);
});
// E6: la insignia «Demo» solo si el servidor corre con NOMOS_DEMO=1.
(async () => {
  const salud = await (await fetch("/health")).json();
  elemento("insignia-demo").hidden = salud.ner !== "desactivado_demo";
})().catch(() => {});
