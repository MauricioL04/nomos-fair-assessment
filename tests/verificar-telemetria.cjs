const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const { test } = require('node:test');

function preparar(responder = async () => ({ ok: true, status: 204 }), resultadoTests = null) {
  const elementos = new Map();
  function el(id) {
    if (!elementos.has(id)) elementos.set(id, {
      id, textContent: '', value: '', hidden: false, listeners: {},
      addEventListener(tipo, cb) { (this.listeners[tipo] ??= []).push(cb); },
      add() {}, focus() { this.enfocado = (this.enfocado ?? 0) + 1; },
      scrollIntoView() { this.desplazado = (this.desplazado ?? 0) + 1; },
      closest() { return null; }, after() {}, remove() {},
      classList: { toggle() {} }, parentElement: { after() {} },
      replaceChildren() { this.hijos = []; },
      append(child) { (this.hijos ??= []).push(child); },
      setAttribute(nombre, valor) { this[nombre] = valor; },
      setRangeText(texto, inicio, fin) { this.value = this.value.slice(0, inicio) + texto + this.value.slice(fin); },
    });
    return elementos.get(id);
  }
  const llamadas = [];
  const contexto = vm.createContext({
    document: { getElementById: el, querySelectorAll: () => [], querySelector: () => null, addEventListener() {},
                createElement: tipo => el(`nuevo-${tipo}`) },
    window: { addEventListener() {}, getSelection: () => 'abc' },
    sessionStorage: { getItem: () => null }, location: { search: '' },
    URLSearchParams, Option: function() {}, console, Date, confirm: () => true,
    setInterval() {}, setTimeout: () => 1, clearTimeout() {}, clearInterval() {},
    fetch: async (ruta, opciones) => {
      if (ruta === '/vacantes') return { ok: true, status: 200, json: async () => [] };
      llamadas.push({ ruta, opciones });
      if (ruta.endsWith('/integridad')) return responder();
      if (ruta.endsWith('/tests')) return { ok: true, status: 200, json: async () => resultadoTests };
      return { ok: true, status: 200, json: async () => ({ pregunta: null }) };
    },
  });
  vm.runInContext(fs.readFileSync(path.join(__dirname, '../web/app.js'), 'utf8'), contexto);
  vm.runInContext('sesion="s"; tokenSesion="token"; capturar=true; editor={valor:()=>"codigo pegado", insertar(){}}; ediciones=1;', contexto);
  return { el, llamadas, contexto, run: codigo => vm.runInContext(codigo, contexto) };
}

test('paste en vuelo espera telemetría con token antes del PUT de código', async () => {
  let liberar;
  const { el, llamadas, run } = preparar(() => new Promise(r => { liberar = r; }));
  el('editor').listeners.paste[0]({ clipboardData: { getData: () => 'externo\n'.repeat(10) } });
  const guardado = run('guardarEscrito()');
  await new Promise(r => setImmediate(r));
  assert.equal(llamadas.length, 1);
  assert.match(llamadas[0].ruta, /integridad$/);
  assert.equal(llamadas[0].opciones.headers['X-Sesion-Token'], 'token');
  liberar({ ok: true, status: 204 });
  await guardado;
  assert.match(llamadas[1].ruta, /codigo$/);
  assert.equal(JSON.parse(llamadas[0].opciones.body).eventos[0].tipo, 'pegado');
  assert.equal(run('telemetria.length'), 0);
});

for (const accion of ['guardar', 'insertar', 'entregar', 'responder']) {
  test(`422 de telemetría no impide ${accion} ni muestra errores`, async () => {
    const { el, llamadas, run } = preparar(async () => ({
      ok: false, status: 422, statusText: 'Unprocessable Entity',
      json: async () => ({ detail: 'telemetria invalida' }),
    }));
    run('registrarTelemetria("copia", {zona:"editor", chars:1})');
    if (accion === 'guardar') await run('guardarEscrito()');
    if (accion === 'insertar') await run('insertarDesdeIA("codigo")');
    if (accion === 'entregar') await el('btn-entregar').listeners.click[0]();
    if (accion === 'responder') {
      el('respuesta').value = 'cursor';
      await el('form-respuesta').listeners.submit[0]({ preventDefault() {} });
    }
    const ultima = llamadas.at(-1);
    assert.equal(ultima.opciones.method, ['entregar', 'responder'].includes(accion) ? 'POST' : 'PUT');
    assert.match(ultima.ruta, new RegExp(`/${{ entregar: 'entregar', responder: 'respuestas' }[accion] ?? 'codigo'}$`));
    assert.equal(run('telemetria.length'), 0, 'descarta el lote inválido');
    assert.equal(el('error').textContent, '');
  });
}

for (const fallo of ['red', 500, 503, 400, 403, 422]) {
  test(`telemetría ${fallo}: reintenta solo red/5xx y no toca errores visibles`, async () => {
    const { el, llamadas, run } = preparar(async () => {
      if (fallo === 'red') throw new TypeError('sin conexión');
      return { ok: false, status: fallo, json: async () => ({ detail: 'fallo' }) };
    });
    el('error').textContent = 'error previo de código';
    run('registrarTelemetria("copia", {zona:"editor", chars:1})');
    await run('enviarTelemetria().catch(() => {})');
    assert.equal(el('error').textContent, 'error previo de código');
    await run('enviarTelemetria().catch(() => {})');
    const reintenta = fallo === 'red' || fallo >= 500;
    assert.equal(llamadas.length, reintenta ? 2 : 1);
    assert.equal(run('telemetria.length'), reintenta ? 1 : 0);
  });
}

test('max_cps enviado se limita a 1000', async () => {
  const { el, llamadas, run } = preparar();
  el('editor').listeners.beforeinput[0]({ inputType: 'insertText', data: 'x'.repeat(1500) });
  await run('enviarTelemetria()');
  const [evento] = JSON.parse(llamadas[0].opciones.body).eventos;
  assert.equal(evento.chars, 1500);
  assert.equal(evento.max_cps, 1000);
});

test('el candidato ve el motivo de una ejecución inválida como texto', async () => {
  const motivo = 'pytest terminó con código 137 <script>texto</script>';
  const { el } = preparar(undefined, { pasados: 0, total: 2, fallidos: [], invalid_reason: motivo });
  await el('btn-tests').listeners.click[0]();
  assert.ok(el('resultado-tests').textContent.includes(motivo));
  assert.equal(el('resultado-tests').hidden, false);
});

test('textarea accesible guarda e inserta en la selección sin cargar paquetes', async () => {
  const { el, run } = preparar();
  await run('crearEditor(document.getElementById("editor"), "abc", () => {globalThis.cambios = 1;}).then(e => {globalThis.creado = e;})');
  const area = el('nuevo-textarea');
  assert.equal(area['aria-label'], 'Código de solution.py');
  assert.equal(area.spellcheck, false);
  assert.equal(run('creado.valor()'), 'abc');
  area.selectionStart = 1;
  area.selectionEnd = 2;
  run('creado.insertar("XYZ")');
  assert.equal(run('creado.valor()'), 'aXYZc');
  area.listeners.input[0]();
  assert.equal(run('cambios'), 1);
});

// F3-API-01: retomar solo conserva el token ante un fallo transitorio (red caída o 5xx): se
// muestra una sola vez. 403/404/otros 4xx, un guardado corrupto o una sesión que no se puede
// retomar son definitivos y lo limpian.
function retomarCon(fallo, guardado = JSON.stringify({ session_id: 's1', token: 't1' })) {
  const p = preparar();
  const borradas = [];
  let pedidos = 0;
  p.contexto.sessionStorage = { getItem: () => guardado, removeItem: clave => borradas.push(clave) };
  p.contexto.fetch = async ruta => {
    pedidos++;
    if (fallo === 'red') throw new TypeError('Failed to fetch');
    if (fallo === 'irretomable') {
      return { ok: true, status: 200, json: async () => ({ fase: 'ejercicio', enunciado: null, codigo: null }) };
    }
    return { ok: false, status: fallo, statusText: 'x', json: async () => ({ detail: 'fallo' }) };
  };
  return { ...p, borradas, pedidos: () => pedidos };
}

for (const fallo of [403, 404, 422, 'irretomable', 'red', 500, 502, 503]) {
  const transitorio = fallo === 'red' || fallo >= 500;
  test(`retomar con ${fallo}: ${transitorio ? 'conserva' : 'borra'} el token`, async () => {
    const { el, run, borradas, pedidos } = retomarCon(fallo);
    await run('retomarSesion()');
    assert.deepEqual(borradas, transitorio ? [] : ['nomos.sesion']);
    assert.equal(run('tokenSesion'), transitorio ? 't1' : null);
    assert.equal(run('sesion'), transitorio ? 's1' : null);
    if (transitorio) {
      assert.match(el('error').textContent, /sigue guardada/);
      const boton = el('nuevo-button');
      assert.equal(boton.textContent, 'Reintentar');
      assert.ok(el('error').hijos.includes(boton));
      await boton.listeners.click.at(-1)();
      await new Promise(r => setImmediate(r));
      assert.equal(pedidos(), 2, 'el botón vuelve a pedir el estado');
    }
  });
}

test('retomar con un guardado corrupto lo limpia sin pedir nada', async () => {
  const { run, borradas, pedidos } = retomarCon('red', '{no es json');
  await run('retomarSesion()');
  assert.deepEqual(borradas, ['nomos.sesion']);
  assert.equal(pedidos(), 0);
  assert.equal(run('tokenSesion'), null);
});

test('con una sesión guardada, el formulario de inicio no crea otra ni pisa el token', async () => {
  const { el, run, pedidos } = retomarCon('red');
  await run('retomarSesion()');
  el('cv').value = 'Mi CV';
  await el('form-inicio').listeners.submit[0]({ preventDefault() {} });
  assert.equal(pedidos(), 1, 'no hubo POST /sesiones');
  assert.equal(run('tokenSesion'), 't1');
  assert.match(el('error').textContent, /Reintentar/);
});

test('evaluador: S2 null sin uso de IA se muestra «no aplica» al cerrar y al revisar', () => {
  const el = () => ({ addEventListener() {} });
  const contexto = vm.createContext({ document: { getElementById: el } });
  vm.runInContext(fs.readFileSync(path.join(__dirname, '../web/evaluador.js'), 'utf8'), contexto);
  const vista = (d) => JSON.parse(JSON.stringify(contexto.vista(d)));
  const NA = 'no aplica (no usó IA)';
  assert.equal(vista({ s1: 1, s2: null, s3: 1, uso_ia: false }).s2, NA);
  assert.equal(vista({ session_id: 'x', senales: { s1: 1, s2: null, s3: 1, uso_ia: false } }).senales.s2, NA);
  assert.equal(vista({ s2: 0.4, uso_ia: true }).s2, 0.4);
  assert.equal(vista({ senales: { s2: 0, uso_ia: true } }).senales.s2, 0);
  assert.equal(vista({ senales: null }).senales, null);
});

// P6.2 · H3: un doble clic no manda dos veces la acción (en la entrevista saltaba una pregunta).
for (const [accion, boton, ruta] of [['responder', 'btn-responder', /respuestas$/],
                                     ['entregar', 'btn-entregar', /entregar$/]]) {
  test(`doble clic en ${accion}: un solo POST y el botón vuelve a habilitarse`, async () => {
    const { el, llamadas } = preparar();
    el('respuesta').value = 'cursor';
    const disparar = accion === 'responder'
      ? () => el('form-respuesta').listeners.submit[0]({ preventDefault() {} })
      : () => el('btn-entregar').listeners.click[0]();
    await Promise.all([disparar(), disparar()]);
    assert.equal(llamadas.filter(l => ruta.test(l.ruta)).length, 1);
    assert.equal(el(boton).disabled, false);
    assert.equal(el(boton)['aria-busy'], 'false');
  });
}

// P6.2 · H5: en pantalla, lenguaje claro; nada de «Error 422: [{…}]».
for (const [status, detail, esperado] of [
  [422, [{ loc: ['body', 'texto'], msg: 'x', type: 'y' }], 'Revisa los datos del formulario.'],
  // QA P6.3: el aviso de red nunca afirma «guardado»; en Responder la respuesta sigue en el campo.
  [503, 'caído', 'No pudimos enviar tu respuesta: sigue en el campo. Revisa tu conexión e intenta de nuevo.'],
  [409, 'La sesión no está en la fase de entrevista', 'La sesión no está en la fase de entrevista'],
]) {
  test(`un ${status} se muestra claro y sin el código`, async () => {
    const p = preparar();
    p.contexto.console = { warn() {} };
    p.contexto.fetch = async () => ({ ok: false, status, statusText: 'x', json: async () => ({ detail }) });
    p.el('respuesta').value = 'cursor';
    await p.el('form-respuesta').listeners.submit[0]({ preventDefault() {} });
    assert.equal(p.el('error').textContent, esperado);
    assert.equal(p.el('btn-responder').disabled, false, 'se puede reintentar');
    assert.equal(p.el('error').enfocado, 1, 'el error de una acción del candidato recibe el foco');
  });
}

// Revisor P6.2: el autoguardado de fondo que falla no le quita el foco al editor (WCAG 3.2.2).
for (const fallo of ['red', 503, 409]) {
  test(`autoguardado con ${fallo}: avisa sin mover el foco ni la página`, async () => {
    const p = preparar();
    p.contexto.console = { warn() {} };
    p.contexto.fetch = async (ruta) => {
      if (ruta.endsWith('/integridad')) return { ok: true, status: 204 };
      if (fallo === 'red') throw new TypeError('Failed to fetch');
      return { ok: false, status: fallo, statusText: 'x', json: async () => ({ detail: 'La sesión no está en la fase de ejercicio' }) };
    };
    await p.run('guardarEscrito()').catch(() => {});
    assert.notEqual(p.el('error').textContent, '', 'el aviso se muestra');
    assert.equal(p.el('error').enfocado, undefined);
    assert.equal(p.el('error').desplazado, undefined);
  });
}

test('el chat muestra `código` como <code> armado con textContent', () => {
  const { el, run } = preparar();
  run('agregarMensaje("ia", "Sigue `next_cursor` hasta <b>null</b>")');
  const code = el('nuevo-code');
  assert.equal(code.textContent, 'next_cursor');
  const div = el('nuevo-div');
  assert.deepEqual(div.hijos.slice(-3), ['Sigue ', code, ' hasta <b>null</b>']);
});

test('tests: si el código no se ejecuta, primero lo que hay que hacer y después el detalle', async () => {
  const { el } = preparar(undefined, { pasados: 0, total: 2, fallidos: [], invalid_reason: 'pytest terminó con código 2' });
  await el('btn-tests').listeners.click[0]();
  const [primera] = el('resultado-tests').textContent.split('\n');
  assert.equal(primera, 'Tu código no se pudo ejecutar. Revisa la sintaxis o la sangría de lo último que cambiaste.');
  assert.match(el('resultado-tests').textContent, /Detalle técnico: pytest terminó con código 2$/);
});

// QA P6.3 · B2: un CV pegado de más de 50 000 caracteres da el aviso de longitud, no «Revisa los datos».
const CV_LARGO = 'El texto del CV supera 50 000 caracteres: quita lo que no sea tu experiencia o sube el archivo.';
test('CV pegado demasiado largo: aviso claro en el cliente y sin POST', async () => {
  const p = preparar();
  p.el('cv-archivo').files = [];
  p.el('cv').value = 'x'.repeat(50_001);
  await p.el('form-inicio').listeners.submit[0]({ preventDefault() {} });
  assert.equal(p.el('error').textContent, CV_LARGO);
  assert.equal(p.llamadas.filter(l => l.ruta === '/sesiones').length, 0);
});

test('CV: el 422 del servidor por longitud se traduce al mismo aviso', async () => {
  const p = preparar();
  p.contexto.console = { warn() {} };
  p.contexto.fetch = async () => ({ ok: false, status: 422, statusText: 'x',
    json: async () => ({ detail: [{ loc: ['body', 'cv'], msg: 'too long', type: 'string_too_long' }] }) });
  p.el('cv-archivo').files = [];
  p.el('cv').value = 'CV corto';
  await p.el('form-inicio').listeners.submit[0]({ preventDefault() {} });
  assert.equal(p.el('error').textContent, CV_LARGO);
});

// QA P6.3 · B3: con ≤ 5 min, «Quedan n minutos» no pisa el aviso de la cámara en #estado.
test('el aviso de la cámara sobrevive al primer tic con poco tiempo', () => {
  const p = preparar();
  p.run('estado(SIN_CAMARA); iniciarReloj(200)');
  assert.match(p.el('estado').textContent, /No pudimos usar la cámara/);
  assert.equal(p.el('aviso-tiempo').textContent, 'Quedan 4 minutos');
});
