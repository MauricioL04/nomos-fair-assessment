// node --test tests/verificar-camara.cjs · las funciones puras de web/camara.js.
// Los casos del seguidor viven en tests/casos_seguidor.json, que también lee el port de Python (CV-B3).
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const assert = require('node:assert/strict');
const { test } = require('node:test');

const cargar = () => import(pathToFileURL(path.join(__dirname, '../web/camara.js')).href);
const CASOS = require('./casos_seguidor.json');

for (const caso of CASOS) {
  test(`seguidor: ${caso.nombre}`, async () => {
    const { nuevoSeguidor } = await cargar();
    const s = nuevoSeguidor();
    const eventos = [];
    for (const [accion, ...args] of caso.pasos) {
      eventos.push(...(accion === 'muestra' ? s.muestra(...args) : s.cerrar(...args)));
    }
    assert.deepEqual(eventos, caso.esperado);
  });
}

test('el intervalo de la cámara no muestrea con la pestaña oculta y sobrevive a un error del detector', () => {
  const fuente = require('node:fs').readFileSync(path.join(__dirname, '../web/camara.js'), 'utf8');
  const cuerpo = fuente.split('const reloj = setInterval(', 2)[1].split('}, MUESTRA_MS);')[0];
  assert.match(cuerpo, /document\.hidden\) return;/);
  assert.ok(cuerpo.indexOf('try {') < cuerpo.indexOf('detectForVideo'));
  assert.equal(fuente.split('setInterval(').length, 2); // un solo intervalo para los dos niveles
});

test('senalesDeConteo', async () => {
  const { senalesDeConteo } = await cargar();
  assert.deepEqual(senalesDeConteo(0), ['rostro_ausente']);
  assert.deepEqual(senalesDeConteo(1), []);
  assert.deepEqual(senalesDeConteo(2), ['mas_de_un_rostro']);
});

test('clasificar, con la base en ceros', async () => {
  const { clasificar } = await cargar();
  const base = { yaw: 0, pitch: 0, h: 0 };
  const c = (o) => clasificar({ yaw: 0, pitch: 0, h: 0, ...o }, base);
  assert.deepEqual(c({ yaw: 31 }), ['cabeza_girada']);
  assert.deepEqual(c({ yaw: -31 }), ['cabeza_girada']);
  assert.deepEqual(c({ yaw: 29 }), []);
  assert.deepEqual(c({ pitch: 21 }), ['cabeza_girada']);
  assert.deepEqual(c({ pitch: -40 }), []); // mirar el teclado no cuenta
  assert.deepEqual(c({ yaw: 31, h: 0.9 }), ['cabeza_girada']);
  assert.deepEqual(c({ h: 0.16 }), ['mirada_fuera']);
  assert.deepEqual(c({ h: -0.16 }), ['mirada_fuera']);
  assert.deepEqual(c({ h: 0.14 }), []);
  assert.deepEqual(c({ yaw: 20, h: 0.2 }), []); // M-02: con la cabeza girada no se mira el iris
  assert.deepEqual(c({ pitch: 11, h: 0.2 }), []);
});

// 478 puntos; el iris de cada ojo en la fracción `iris` entre sus comisuras. Los ojos tienen
// distinto ancho (0.10 y 0.20): así un emparejamiento fijo por índice da otra `h` al cruzar los iris.
function rostro({ iris = 0.5 } = {}) {
  const p = Array.from({ length: 478 }, () => ({ x: 0.5, y: 0.5, z: 0 }));
  p[33] = { x: 0.30, y: 0.4, z: 0 };
  p[133] = { x: 0.40, y: 0.4, z: 0 };
  p[362] = { x: 0.55, y: 0.4, z: 0 };
  p[263] = { x: 0.75, y: 0.4, z: 0 };
  p[468] = { x: 0.30 + 0.1 * iris, y: 0.4, z: 0 };
  p[473] = { x: 0.55 + 0.2 * iris, y: 0.4, z: 0 };
  return p;
}

const rad = (g) => (g * Math.PI) / 180;
const Ry = (g) => [[Math.cos(rad(g)), 0, Math.sin(rad(g))], [0, 1, 0], [-Math.sin(rad(g)), 0, Math.cos(rad(g))]];
const Rx = (g) => [[1, 0, 0], [0, Math.cos(rad(g)), -Math.sin(rad(g))], [0, Math.sin(rad(g)), Math.cos(rad(g))]];
const por = (A, B) => A.map((fila) => B[0].map((_, j) => fila.reduce((s, v, k) => s + v * B[k][j], 0)));

// Matriz 4x4 por columnas (como facialTransformationMatrixes[0].data) de una rotación 3x3.
function matriz(R, escala = 1) {
  const m = [];
  for (let col = 0; col < 4; col++) for (let f = 0; f < 4; f++) m.push((f < 3 && col < 3 ? R[f][col] : +(f === col)) * escala);
  return m;
}
const rotacionY = (grados, escala = 1) => matriz(Ry(grados), escala);

test('orientacion', async () => {
  const { orientacion } = await cargar();
  const identidad = orientacion(rostro(), rotacionY(0));
  assert.ok(Math.abs(identidad.yaw) < 1e-9 && Math.abs(identidad.pitch) < 1e-9);
  assert.ok(Math.abs(identidad.h - 0.5) < 1e-9);
  const yaw30 = Math.abs(orientacion(rostro(), rotacionY(30)).yaw);
  assert.ok(Math.abs(yaw30 - 30) < 0.01, String(yaw30));
  assert.ok(Math.abs(Math.abs(orientacion(rostro(), rotacionY(30, 1.3)).yaw) - yaw30) < 1e-9); // M-01
  // Pitch: 25° sobre X da +25. Rotación mixta Ry(30)·Rx(15): yaw 30 y pitch 15.
  const pitch25 = orientacion(rostro(), matriz(Rx(25)));
  assert.ok(Math.abs(pitch25.pitch - 25) < 1e-9 && Math.abs(pitch25.yaw) < 1e-9, JSON.stringify(pitch25));
  const mixta = orientacion(rostro(), matriz(por(Ry(30), Rx(15)), 1.3));
  assert.ok(Math.abs(mixta.yaw - 30) < 1e-9 && Math.abs(mixta.pitch - 15) < 1e-9, JSON.stringify(mixta));
  // Cambiar de lugar los dos iris no cambia h: cada uno se empareja con el ojo más cercano.
  assert.ok(Math.abs(orientacion(rostro({ iris: 0.8 }), rotacionY(0)).h - 0.8) < 1e-9);
  const cruzado = rostro({ iris: 0.8 });
  [cruzado[468], cruzado[473]] = [cruzado[473], cruzado[468]];
  assert.ok(Math.abs(orientacion(cruzado, rotacionY(0)).h - 0.8) < 1e-9);
  const sinAncho = rostro();
  sinAncho[133] = { ...sinAncho[33] };
  assert.equal(orientacion(sinAncho, rotacionY(0)), null);
  assert.equal(orientacion(rostro(), undefined), null);
  assert.equal(orientacion(rostro().slice(0, 468), rotacionY(0)), null); // sin iris
});

test('linea base', async () => {
  const { nuevaLineaBase } = await cargar();
  const b = nuevaLineaBase();
  for (let i = 0; i < 31; i++) b.agregar({ yaw: 0, pitch: 1, h: 0.5 });
  for (let i = 0; i < 28; i++) b.agregar({ yaw: 40, pitch: 1, h: 0.5 });
  assert.equal(b.valor(), null); // 59 muestras
  b.agregar({ yaw: 40, pitch: 1, h: 0.5 }); // 60: 29 desviadas
  assert.deepEqual(b.valor(), { yaw: 0, pitch: 1, h: 0.5 });
  // No se reestima: ni la 61 ni 70 muestras desviadas más (una ventana móvil daría 90) la cambian.
  for (let i = 0; i < 70; i++) b.agregar({ yaw: 90, pitch: 90, h: 1 });
  assert.deepEqual(b.valor(), { yaw: 0, pitch: 1, h: 0.5 });
});
