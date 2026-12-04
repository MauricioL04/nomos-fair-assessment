// Cámara opcional (§2.11, ADR-P21 y ADR-P21v2). Solo emite episodios con su inicio y su duración:
// `rostro_ausente` y `mas_de_un_rostro` en los dos niveles, y `cabeza_girada` y `mirada_fuera` solo
// con el nivel «orientacion». La imagen, las cajas, los puntos, los ángulos, la razón del iris y la
// línea base se descartan aquí mismo y nunca salen del navegador (Decisión 5).
// Este archivo no hace peticiones de red: los eventos los envía app.js con el resto de la
// telemetría. El bundle de MediaPipe sí lo intenta (métricas a Google) y la CSP lo bloquea.

const MUESTRA_MS = 500; // 2 muestras por segundo, fijas en los dos niveles (ADR-P21v2, Decisión 2)
const BASE = "/app/vendor/mediapipe";

// Calibrables. `miradaHorizontal` y `signoPitchArriba` son supuestos que fija la QA (CV-Q1).
export const UMBRALES = Object.freeze({
  minMs: Object.freeze({ rostro_ausente: 2000, mas_de_un_rostro: 2000, cabeza_girada: 2000, mirada_fuera: 3000 }),
  yawGrados: 30,
  pitchArribaGrados: 20,
  cabezaFrontalGrados: 10,
  miradaHorizontal: 0.15,
  signoPitchArriba: 1,
  muestrasBase: 60,
});

// Puro: `activos` trae los tipos que se cumplen en la muestra; se siguen solo las claves de `minMs`.
// Un episodio empieza en la primera muestra que cumple y termina en la primera que no. Solo se emite
// si dura al menos `minMs[tipo]` (el parpadeo del detector no viaja). Si entre dos muestras pasan
// más de `maxHuecoMs` (pestaña oculta, detector caído), lo abierto se cierra en la última muestra
// vista: no se inventa un episodio durante el hueco.
export function nuevoSeguidor({ minMs = UMBRALES.minMs, maxHuecoMs = 2 * MUESTRA_MS } = {}) {
  const tipos = Object.keys(minMs);
  const inicio = Object.fromEntries(tipos.map((tipo) => [tipo, null]));
  let ultima = null;
  function terminar(tipo, t, salida) {
    if (inicio[tipo] !== null && t - inicio[tipo] >= minMs[tipo]) {
      salida.push({ tipo, t: inicio[tipo], duracion_ms: t - inicio[tipo] });
    }
    inicio[tipo] = null;
  }
  return {
    muestra(activos, t) {
      const salida = [];
      if (maxHuecoMs !== null && ultima !== null && t - ultima > maxHuecoMs) {
        for (const tipo of tipos) terminar(tipo, ultima, salida);
      }
      ultima = t;
      for (const tipo of tipos) {
        if (activos.includes(tipo)) inicio[tipo] ??= t;
        else terminar(tipo, t, salida);
      }
      return salida;
    },
    // Tras un hueco (pestaña oculta, detector caído) no se alarga lo abierto más allá de la última
    // muestra vista + maxHuecoMs.
    cerrar(t) {
      const salida = [];
      const fin = maxHuecoMs !== null && ultima !== null ? Math.min(t, ultima + maxHuecoMs) : t;
      for (const tipo of tipos) terminar(tipo, fin, salida);
      return salida;
    },
  };
}

export function senalesDeConteo(n) {
  if (n === 0) return ["rostro_ausente"];
  return n >= 2 ? ["mas_de_un_rostro"] : [];
}

const grados = (rad) => (rad * 180) / Math.PI;
const OJOS = [[33, 133], [362, 263]]; // comisuras; los párpados no se usan (no hay apertura del ojo)

// Puro. `matriz`: los 16 números por columnas de facialTransformationMatrixes[0].data. El yaw no
// cambia con la escala de la matriz (M-01). `h`: razón horizontal del iris respecto de las comisuras,
// media de los dos ojos; cada iris (468 y 473) va con el ojo cuyo punto medio tenga más cerca.
export function orientacion(landmarks, matriz) {
  const R = (f, c) => matriz?.[c * 4 + f];
  const yaw = grados(Math.atan2(-R(2, 0), Math.hypot(R(2, 1), R(2, 2))));
  const pitch = grados(Math.atan2(R(2, 1), R(2, 2)));
  const ojos = OJOS.map(([a, b]) => [landmarks?.[a], landmarks?.[b]]);
  const razones = [468, 473].map((i) => {
    const iris = landmarks?.[i];
    const distancia = ([a, b]) => Math.hypot(iris?.x - (a?.x + b?.x) / 2, iris?.y - (a?.y + b?.y) / 2);
    const [a, b] = distancia(ojos[0]) <= distancia(ojos[1]) ? ojos[0] : ojos[1];
    return (iris?.x - Math.min(a?.x, b?.x)) / Math.abs(a?.x - b?.x);
  });
  const h = (razones[0] + razones[1]) / 2;
  return [yaw, pitch, h].every(Number.isFinite) ? { yaw, pitch, h } : null;
}

const mediana = (valores) => {
  const v = [...valores].sort((a, b) => a - b);
  const k = v.length >> 1;
  return v.length % 2 ? v[k] : (v[k - 1] + v[k]) / 2;
};

// Línea base única: la mediana de las primeras `n` muestras válidas. No se reestima, y las muestras
// se sueltan apenas está lista (la serie no se guarda más de lo necesario).
export function nuevaLineaBase(n = UMBRALES.muestrasBase) {
  let muestras = [];
  let base = null;
  return {
    agregar(o) {
      if (base !== null) return;
      muestras.push(o);
      if (muestras.length < n) return;
      base = Object.freeze({
        yaw: mediana(muestras.map((m) => m.yaw)),
        pitch: mediana(muestras.map((m) => m.pitch)),
        h: mediana(muestras.map((m) => m.h)),
      });
      muestras = null;
    },
    valor: () => base,
  };
}

// Puro. Mirar abajo (al teclado) no es `cabeza_girada`, y la mirada solo cuenta con la cabeza de
// frente (M-02): la razón del iris no es invariante a la pose.
export function clasificar(o, base, u = UMBRALES) {
  const dYaw = o.yaw - base.yaw;
  const dPitch = o.pitch - base.pitch;
  if (Math.abs(dYaw) > u.yawGrados || dPitch * u.signoPitchArriba > u.pitchArribaGrados) return ["cabeza_girada"];
  const deFrente = Math.abs(dYaw) <= u.cabezaFrontalGrados && Math.abs(dPitch) <= u.cabezaFrontalGrados;
  return deFrente && Math.abs(o.h - base.h) > u.miradaHorizontal ? ["mirada_fuera"] : [];
}

// Pide solo video (sin audio) y mide cada 500 ms con un solo modelo, según el nivel aceptado:
// `FaceDetector` con "rostros" (como la v1) y `FaceLandmarker` sin blendshapes con "orientacion".
// Lanza `NotAllowedError` si se niega el permiso y `NotSupportedError` sin contexto seguro o sin
// dispositivo.
export async function iniciarCamara({ video, nivel = "rostros", alEvento, alConteo }) {
  if (nivel !== "rostros" && nivel !== "orientacion") throw new TypeError("Nivel de cámara no válido");
  if (!globalThis.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    throw Object.assign(new Error("Cámara no disponible"), { name: "NotSupportedError" });
  }
  const flujo = await navigator.mediaDevices.getUserMedia({ video: { width: 320, height: 240 }, audio: false });
  let detector;
  try {
    const { FilesetResolver, FaceDetector, FaceLandmarker } = await import(`${BASE}/vision_bundle.mjs`);
    const archivos = await FilesetResolver.forVisionTasks(`${BASE}/wasm`);
    detector = nivel === "orientacion"
      ? await FaceLandmarker.createFromOptions(archivos, {
        baseOptions: { modelAssetPath: `${BASE}/face_landmarker_sin_blendshapes.task`, delegate: "CPU" },
        runningMode: "VIDEO",
        numFaces: 2,
        outputFaceBlendshapes: false,
        outputFacialTransformationMatrixes: true,
      })
      : await FaceDetector.createFromOptions(archivos, {
        baseOptions: { modelAssetPath: `${BASE}/blaze_face_short_range.tflite` },
        runningMode: "VIDEO",
        minDetectionConfidence: 0.5,
      });
    video.srcObject = flujo;
    await video.play();
  } catch (e) {
    for (const pista of flujo.getTracks()) pista.stop();
    throw e;
  }
  const seguidor = nuevoSeguidor();
  const base = nuevaLineaBase(); // vive solo en este cierre: muere con la pestaña o al apagar
  const contar = (r) => {
    const n = r.detections.length; // solo el conteo
    alConteo(n);
    return senalesDeConteo(n);
  };
  const orientar = (r) => {
    const n = r.faceLandmarks.length;
    alConteo(n);
    const activos = senalesDeConteo(n);
    if (n !== 1) return activos; // con 0 o 2 rostros no se calcula la orientación de nadie
    const o = orientacion(r.faceLandmarks[0], r.facialTransformationMatrixes?.[0]?.data);
    if (o === null) return activos;
    if (base.valor() === null) base.agregar(o);
    else activos.push(...clasificar(o, base.valor()));
    return activos;
  };
  const medir = nivel === "orientacion" ? orientar : contar;
  const reloj = setInterval(() => {
    // Sin cuadro, con la pestaña oculta o si el detector falla, no hay muestra: el hueco cierra
    // lo abierto en la siguiente (maxHuecoMs) y un error no detiene el intervalo.
    if (video.readyState < 2 || document.hidden) return;
    try {
      const activos = medir(detector.detectForVideo(video, performance.now()));
      for (const evento of seguidor.muestra(activos, Date.now())) alEvento(evento);
    } catch {
      /* muestra perdida */
    }
  }, MUESTRA_MS);
  return {
    // Cierra los episodios abiertos sin apagar (antes de entregar y al salir de la página).
    cerrar: () => seguidor.cerrar(Date.now()),
    apagar() {
      clearInterval(reloj);
      for (const pista of flujo.getTracks()) pista.stop();
      video.srcObject = null;
      detector.close();
      return seguidor.cerrar(Date.now());
    },
  };
}
