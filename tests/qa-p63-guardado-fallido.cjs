// QA P6.3 (bug B1): si el autoguardado falla por red, la edición no se vuelve a enviar al
// entregar ni al correr tests, porque guardarEscrito() pone `pendiente = null` antes del PUT.
// Estas pruebas fallaban antes del arreglo y lo protegen de una regresión.
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const { test } = require('node:test');

function preparar() {
  const els = new Map();
  const el = (id) => {
    if (!els.has(id)) els.set(id, { id, textContent: '', value: '', hidden: false, listeners: {},
      addEventListener(t, cb) { (this.listeners[t] ??= []).push(cb); }, add() {}, focus() {},
      scrollIntoView() {}, closest() { return null; }, after() {}, remove() {}, classList: { toggle() {} },
      parentElement: { after() {} }, replaceChildren() {}, append() {}, setAttribute() {} });
    return els.get(id);
  };
  const puts = [];
  const intervalos = []; // el de 10 s (telemetría y reintento del guardado) es el primero
  const ventana = {};
  let red = false;
  const ctx = vm.createContext({
    document: { getElementById: el, querySelectorAll: () => [], querySelector: () => null, addEventListener() {},
                createElement: (t) => el(`nuevo-${t}`) },
    window: { addEventListener(t, cb) { (ventana[t] ??= []).push(cb); }, getSelection: () => '' }, sessionStorage: { getItem: () => null },
    location: { search: '' }, URLSearchParams, Option: function () {}, console: { warn() {} }, Date,
    confirm: () => true, setInterval(cb) { intervalos.push(cb); }, setTimeout: () => 1, clearTimeout() {}, clearInterval() {},
    fetch: async (ruta, op) => {
      if (ruta === '/vacantes') return { ok: true, status: 200, json: async () => [] };
      if (ruta.endsWith('/codigo')) { if (red) throw new TypeError('Failed to fetch'); puts.push(JSON.parse(op.body).codigo); return { ok: true, status: 204 }; }
      return { ok: true, status: 200, json: async () => ({ pregunta: null }) };
    },
  });
  vm.runInContext(fs.readFileSync(path.join(__dirname, '../web/app.js'), 'utf8'), ctx);
  vm.runInContext('sesion="s"; tokenSesion="t"; capturar=true; editor={valor:()=>"codigo con LINEA_NUEVA", insertar(){}};', ctx);
  return { el, puts, intervalos, ventana, ctx, run: (c) => vm.runInContext(c, ctx), setRed: (v) => { red = v; } };
}

test('B1: tras un autoguardado fallido por red, entregar envía la última edición', async () => {
  const p = preparar();
  p.run('programarGuardado()');          // el candidato escribió
  p.setRed(true);
  await p.run('guardarEscrito()').catch(() => {}); // autoguardado sin red
  p.setRed(false);                        // vuelve la red; no escribe más
  await p.el('btn-entregar').listeners.click[0]();
  assert.ok(p.puts.includes('codigo con LINEA_NUEVA'), 'la edición nunca llegó al servidor antes de entregar');
});

test('B1: el aviso de red no dice «Tu trabajo está guardado» cuando el guardado falló', async () => {
  const p = preparar();
  p.run('programarGuardado()');
  p.setRed(true);
  await p.run('guardarEscrito()').catch(() => {});
  assert.doesNotMatch(p.el('error').textContent, /está guardado/);
});

// Corrección de B1: si el guardado forzado falla, la acción no sigue y el aviso lo dice.
test('B1: sin red al entregar, no se entrega con el código viejo', async () => {
  const p = preparar();
  p.run('programarGuardado()');
  p.setRed(true);
  await p.el('btn-entregar').listeners.click[0]();
  assert.notEqual(p.el('estado').textContent, 'Sesión terminada', 'no debe entregar');
  assert.match(p.el('error').textContent, /No pudimos guardar tu último cambio/);
  assert.equal(p.el('guardado').textContent, 'sin guardar');
});

test('B1: sin red al correr tests, no se corren con el código viejo', async () => {
  const p = preparar();
  p.run('programarGuardado()');
  p.setRed(true);
  await p.el('btn-tests').listeners.click[0]();
  assert.equal(p.el('resultado-tests').textContent, '', 'no debe correr los tests');
  assert.match(p.el('error').textContent, /No pudimos guardar tu último cambio/);
});

// Revisión de fix/qa-p63 (vuelta 2).
const espera = async () => { for (let i = 0; i < 20; i++) await new Promise((r) => setImmediate(r)); };

test('Insertar IA: el editor va en solo lectura durante el PUT y, si falla, se quita solo lo insertado', async () => {
  const p = preparar();
  const estados = [];
  p.run('var __v = "base"; editor = {valor: () => __v, insertar(t) { __v += t; }, fijar(t) { __v = t; }, bloquear: (si) => __bloqueos.push(si)};');
  p.ctx.__bloqueos = estados;
  p.setRed(true);
  await p.run('insertarDesdeIA("<IA>")').catch(() => {});
  assert.deepEqual(estados, [true, false], 'se bloquea y se libera aunque falle');
  assert.equal(p.run('editor.valor()'), 'base');
});

test('autoguardado caído por red: el intervalo de 10 s lo reintenta y limpia el aviso', async () => {
  const p = preparar();
  p.run('programarGuardado()');
  p.setRed(true);
  await p.run('guardarEscrito()').catch(() => {});
  assert.match(p.el('error').textContent, /No pudimos guardar/);
  p.setRed(false);
  p.intervalos[0]();
  await espera();
  assert.deepEqual(p.puts, ['codigo con LINEA_NUEVA']);
  assert.equal(p.el('guardado').textContent, 'guardado');
  assert.equal(p.el('error').textContent, '');
  p.intervalos[0]();
  await espera();
  assert.equal(p.puts.length, 1, 'sin cambios pendientes no reintenta');
});

test('beforeunload pide confirmar solo con un cambio sin guardar', async () => {
  const p = preparar();
  let avisos = 0;
  const ev = { preventDefault() { avisos += 1; } };
  p.ventana.beforeunload[0](ev);
  p.run('programarGuardado()');
  p.ventana.beforeunload[0](ev);
  await p.run('guardarEscrito()');
  p.ventana.beforeunload[0](ev);
  assert.equal(avisos, 1);
});

test('al vencer el tiempo con el guardado fallido, se avisa que el último cambio no alcanzó', async () => {
  const p = preparar();
  p.run('programarGuardado()');
  p.setRed(true);
  p.run('fin = Date.now() - 1; reloj = 1;');
  await p.run('tic()');
  assert.match(p.el('error').textContent, /no alcanzó a guardarse/);
});

test('vencido el tiempo sin red, en la entrevista no se reintenta el PUT ni se pisa el aviso', async () => {
  const p = preparar();
  let red = true;
  let intentos = 0;
  p.ctx.fetch = async (ruta) => {
    if (ruta.endsWith('/codigo')) {
      intentos += 1;
      if (red) throw new TypeError('Failed to fetch');
      return { ok: false, status: 409, statusText: 'x', json: async () => ({ detail: 'La sesión no está en la fase de ejercicio' }) };
    }
    return { ok: true, status: 200, json: async () => ({ fase: 'entrevista', pregunta: '¿Por qué?' }) };
  };
  p.run('programarGuardado()');
  p.run('fin = Date.now() - 1; reloj = 1;');
  await p.run('tic()');
  assert.match(p.el('error').textContent, /no alcanzó a guardarse/);
  red = false;
  const antes = intentos;
  p.intervalos[0]();
  await espera();
  assert.equal(intentos, antes, 'en la entrevista ya no hay PUT /codigo que reintentar');
  assert.match(p.el('error').textContent, /no alcanzó a guardarse/);
  let avisos = 0;
  p.ventana.beforeunload[0]({ preventDefault() { avisos += 1; } });
  assert.equal(avisos, 0, 'en la entrevista no se pide confirmar al cerrar');
});

test('un 422 con detail de texto muestra el texto del servidor; el de `codigo` tiene aviso propio', async () => {
  const p = preparar();
  p.ctx.fetch = async () => ({ ok: false, status: 422, statusText: 'x',
    json: async () => ({ detail: 'El PDF está protegido: quítale la contraseña o pega el texto.' }) });
  await p.run('llamar("POST", "/sesiones", {})').catch(() => {});
  assert.equal(p.el('error').textContent, 'El PDF está protegido: quítale la contraseña o pega el texto.');
  p.ctx.fetch = async () => ({ ok: false, status: 422, statusText: 'x',
    json: async () => ({ detail: [{ loc: ['body', 'codigo'], msg: 'too long', type: 'string_too_long' }] }) });
  await p.run('llamar("PUT", "/sesiones/s/codigo", {})').catch(() => {});
  assert.match(p.el('error').textContent, /^Tu código supera 50 000 caracteres/);
});
