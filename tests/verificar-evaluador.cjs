// CV-F3: pintarAviso y pintarPuntaje de web/evaluador.js con un DOM falso (solo texto, sin innerHTML).
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const { test } = require('node:test');

class Nodo {
  constructor(tag) { this.tag = tag; this.hijos = []; this.texto = ''; this.hidden = false; }
  set textContent(v) { this.texto = String(v); this.hijos = []; }
  get textContent() { return this.texto + this.hijos.map((h) => (typeof h === 'string' ? h : h.textContent)).join(''); }
  get childNodes() { return this.texto ? [this.texto, ...this.hijos] : this.hijos; }
  set innerHTML(_) { throw new Error('innerHTML usado'); }
  append(...h) { this.hijos.push(...h); }
  replaceChildren(...h) { this.texto = ''; this.hijos = h; }
  setAttribute() {} removeAttribute() {} addEventListener() {} focus() {}
}

function cargar() {
  const ids = new Map();
  const document = {
    getElementById: (id) => (ids.has(id) ? ids : ids.set(id, new Nodo('div'))).get(id),
    createElement: (tag) => new Nodo(tag),
  };
  const ctx = vm.createContext({ document, fetch: () => Promise.reject(new Error('sin red')), console });
  vm.runInContext(fs.readFileSync(path.join(__dirname, '..', 'web', 'evaluador.js'), 'utf8'), ctx);
  const motivos = () => document.getElementById('motivos').hijos;
  return { ctx, motivos, nota: () => document.getElementById('alertas-nota') };
}

const R8 = { regla: 'R8_mas_de_un_rostro', motivo: 'Más de un rostro en cuadro durante 4.5 s',
             notas: ['Nota del detector.', 'Otra persona en cuadro no prueba ayuda.'] };
const JUEZ = 'El juez citó algo que no está en la sesión';

test('cada alerta sale una vez con sus notas y los motivos ajenos a integridad se conservan', () => {
  const { ctx, motivos } = cargar();
  ctx.pintarAviso({ revision_humana: true, motivos_revision: [`${R8.motivo} (R8)`, JUEZ] }, { alertas: [R8] });
  const items = motivos();
  assert.equal(items.length, 2);
  assert.equal(items[0].tag, 'li');
  assert.deepEqual(items[0].hijos.filter((h) => h.tag === 'small').map((h) => h.textContent), R8.notas);
  assert.equal(items[0].textContent, `${R8.motivo} (R8)${R8.notas.join('')}`);
  assert.equal(items[1].textContent, JUEZ);
});

test('la lista vieja sin sufijo (mostrarDetalle) tampoco duplica la alerta', () => {
  const { ctx, motivos } = cargar();
  ctx.pintarAviso({ revision_humana: true, motivos_revision: [R8.motivo] }, { alertas: [R8] });
  assert.equal(motivos().length, 1);
});

test('sin integridad, la lista sale tal cual de motivos_revision', () => {
  const { ctx, motivos } = cargar();
  ctx.pintarAviso({ revision_humana: true, motivos_revision: [`${R8.motivo} (R8)`, JUEZ] }, null);
  assert.deepEqual(motivos().map((li) => li.textContent), [`${R8.motivo} (R8)`, JUEZ]);
});

test('el contexto de r9 muestra episodios, segundos y su nota; sin clave no se muestra nada', () => {
  const { ctx, nota } = cargar();
  const s = { revision_humana: false, fase: 'terminada' };
  ctx.pintarPuntaje(s, null, { contexto: {} });
  assert.equal(nota().textContent, '');
  const NO = 'Girar la cabeza no prueba ayuda.';
  ctx.pintarPuntaje(s, null, { contexto: { r9_cabeza_girada: { episodios: 2, segundos: 20.25, nota: NO } } });
  assert.equal(nota().textContent,
               'Contexto (no pide revisión):Cabeza girada lejos de la pantalla: 2 episodios, 20,3 s.' + NO);
  assert.ok(nota().hijos.some((h) => h.tag === 'small' && h.textContent === NO));
  ctx.pintarPuntaje(s, null, { contexto: { r10_mirada_fuera: { episodios: 1, segundos: 3, nota: NO } } });
  assert.match(nota().textContent, /Mirada fuera de la pantalla: 1 episodio, 3 s\./);
});
