"""H3 de la cámara, solo simulación (C4, §2.11). Sin red y sin inferir el tono de piel de nadie.

Desde el 20/11/2026 (decisión de Mauricio) la única alerta de la cámara es R8 (más de un rostro);
R7 (rostro ausente) es solo contexto para el evaluador. Aquí R8 se reporta como alerta y R7 como
tasa descriptiva por grupo: sus escenarios quedan como evidencia de por qué se degradó (ningún N
de 5, 10 o 20 s daba un DIR con límite inferior ≥ 0.80 cuando el detector falla más en un grupo).

Cada sesión simula, a 2 muestras por segundo, cuántos rostros ve el detector:
- fallos del detector correlacionados en el tiempo (cadena de Markov: tasa por grupo y
  persistencia), porque con mala luz una cámara web falla varios cuadros seguidos;
- miradas fuera de la pantalla (teclado, segundo monitor) iguales para todos los grupos;
- opcional, una segunda persona que pasa al fondo, con una tasa por grupo (R8).
Los episodios salen de `Seguidor`, el mismo algoritmo de `nuevoSeguidor` en `web/camara.js`, y
las alertas de `integridad.informe`. En el Seminario 1 no hay piloto con la cámara (BQ-2): no hay
`piloto()`.

Desde el 21/11 (CV-B3, ADR-P21v2, Decisión 8) también R9 (cabeza girada) y R10 (mirada fuera):
ángulos verdaderos más ruido AR(1) con un σ por grupo, la línea base de las primeras 60 muestras,
la clasificación de `clasificar` y la regla de degradación (Decisión 4). Todo es supuesto.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Iterable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from nomos.fairness.metrics import tasa_alertas
from nomos.integridad import POLITICA, SEMILLA_INTEGRIDAD, VERSION_POLITICA, informe, registrar

SALIDA = Path("data/results/camara_20261121/camara_sesgo.json")  # la del 20/11 no se toca
MUESTRA_MS = 500
EPISODIO_MIN_MS = 2000
MIN_MS = {"rostro_ausente": 2000, "mas_de_un_rostro": 2000, "cabeza_girada": 2000,
          "mirada_fuera": 3000}  # UMBRALES.minMs de web/camara.js
AHORA = datetime(2026, 11, 22, tzinfo=UTC)
MODEL_CARD = ("https://storage.googleapis.com/mediapipe-assets/"
              "MediaPipe%20BlazeFace%20Model%20Card%20(Short%20Range).pdf")

# Tasa de fallo por imagen del detector según el grupo (1 − recall del model card).
ESCENARIOS: dict[str, dict] = {
    "balanceado": {"fallo": {"a": 0.0, "b": 0.0}},
    "estres": {"fallo": {"a": 0.0, "b": 0.053}},  # recall 94.7-100 % por tono de piel
    "luz_baja": {"fallo": {"a": 0.0, "b": 0.053}, "persistencia": 0.97},
    "estres_region": {"fallo": {"a": 0.0, "b": 0.075}},  # recall 92.5-100 % por subregión
    "peor_caso": {"fallo": {"a": 0.0, "b": 0.13}},  # cota del IC 95 % con 75 imágenes por grupo
    # R8 como posible indicador socioeconómico: más gente al fondo en una vivienda compartida.
    # Supuesto (sin dato publicado): 1 frente a 4 pasos por hora, de 2 s de media.
    "persona_al_fondo": {"fallo": {"a": 0.0, "b": 0.0}, "fondo_por_hora": {"a": 1.0, "b": 4.0}},
}
ESCENARIO_PARA_N = "estres"  # evidencia de R7: el escenario con que se iba a elegir N
ESCENARIO_PARA_K = "persona_al_fondo"  # R8: el único escenario con una segunda persona en cuadro


# R9 y R10 (ADR-P21v2, Decisión 8): σ del error de la pose y de la mirada por grupo, en grados.
ESCENARIOS_ORIENTACION: dict[str, dict] = {
    "orientacion_balanceado": {"sigma_pose": {"a": 5, "b": 5}, "sigma_mirada": {"a": 10, "b": 10}},
    # Face Mesh V2: 2.49-2.90 % IOD por tono de piel (×1.165).
    "orientacion_estres_pose": {"sigma_pose": {"a": 5, "b": 5.82},
                                "sigma_mirada": {"a": 10, "b": 10}},
    # Akgül et al. (2026): 10.39° frente a 11.76° (×1.13).
    "orientacion_estres_mirada": {"sigma_pose": {"a": 5, "b": 5},
                                  "sigma_mirada": {"a": 10, "b": 11.32}},
    # Sin dato publicado (gafas y poca luz): cota de estrés.
    "orientacion_gafas_luz": {"sigma_pose": {"a": 5, "b": 10}, "sigma_mirada": {"a": 10, "b": 20},
                              "persistencia": 0.97},
}
ESCENARIO_R9 = "orientacion_estres_pose"
ESCENARIO_R10 = "orientacion_estres_mirada"
ESCENARIO_HONESTO = "orientacion_balanceado"
UMBRALES_MIRADA_GRADOS = (20, 30, 40)  # sensibilidad (M-04): borde ~19°, 30 cm fuera ~43°
# Valor por defecto del orquestador (21/11); Mauricio puede cambiarlo antes de ver el JSON
# (Plan_Arquitectura §9).
TASA_HONESTA_MAX = 0.10
# Umbrales por muestra de `UMBRALES` en web/camara.js (en grados; la mirada va aparte).
YAW_GRADOS, PITCH_ARRIBA_GRADOS, CABEZA_FRONTAL_GRADOS, MUESTRAS_BASE = 30, 20, 10, 60


class Seguidor:
    """Port 1:1 de `nuevoSeguidor` (web/camara.js): `activos` trae los tipos que se cumplen."""

    def __init__(self, min_ms: dict[str, int] = MIN_MS,
                 max_hueco_ms: int | None = 2 * MUESTRA_MS) -> None:
        self.min_ms = min_ms
        self.max_hueco_ms = max_hueco_ms
        self.inicio: dict[str, int | None] = dict.fromkeys(min_ms)
        self.ultima: int | None = None

    def _terminar(self, tipo: str, t: int, salida: list[dict]) -> None:
        inicio = self.inicio[tipo]
        if inicio is not None and t - inicio >= self.min_ms[tipo]:
            salida.append({"tipo": tipo, "t": inicio, "duracion_ms": t - inicio})
        self.inicio[tipo] = None

    def muestra(self, activos: Iterable[str], t: int) -> list[dict]:
        activos = set(activos)
        salida: list[dict] = []
        if self.max_hueco_ms is not None and self.ultima is not None and t - self.ultima > self.max_hueco_ms:
            for tipo in self.inicio:
                self._terminar(tipo, self.ultima, salida)
        self.ultima = t
        for tipo in self.inicio:
            if tipo in activos:
                if self.inicio[tipo] is None:
                    self.inicio[tipo] = t
            else:
                self._terminar(tipo, t, salida)
        return salida

    def cerrar(self, t: int) -> list[dict]:
        salida: list[dict] = []
        if self.max_hueco_ms is not None and self.ultima is not None:
            t = min(t, self.ultima + self.max_hueco_ms)
        for tipo in self.inicio:
            self._terminar(tipo, t, salida)
        return salida


def senales_de_conteo(n: int) -> list[str]:
    """`senalesDeConteo` de web/camara.js."""
    if n == 0:
        return ["rostro_ausente"]
    return ["mas_de_un_rostro"] if n >= 2 else []


def _fallos(rng: np.random.Generator, n: int, muestras: int, p: float, persistencia: float) -> np.ndarray:
    """Markov de dos estados con tasa estacionaria `p` y P(seguir fallando) = `persistencia`."""
    fallo = np.zeros((n, muestras), dtype=bool)
    if p <= 0:
        return fallo
    entrar = p * (1 - persistencia) / (1 - p)
    estado = rng.random(n) < p
    for i in range(muestras):
        fallo[:, i] = estado
        u = rng.random(n)
        estado = np.where(estado, u < persistencia, u < entrar)
    return fallo


def _intervalos(rng: np.random.Generator, n: int, muestras: int, por_hora: float, media_s: float) -> np.ndarray:
    """Intervalos de Poisson (inicio uniforme, duración exponencial) marcados en la serie."""
    marca = np.zeros((n, muestras), dtype=bool)
    horas = muestras * MUESTRA_MS / 3_600_000
    for fila in range(n):
        for _ in range(rng.poisson(por_hora * horas)):
            inicio = int(rng.integers(muestras))
            largo = max(1, math.ceil(rng.exponential(media_s) * 1000 / MUESTRA_MS))
            marca[fila, inicio:inicio + largo] = True
    return marca


def episodios(conteos: np.ndarray) -> list[dict]:
    """Pasa una serie de conteos por el seguidor; solo hace falta llamarlo donde el conteo cambia."""
    seguidor = Seguidor(max_hueco_ms=None)  # la serie simulada no tiene huecos: se salta lo repetido
    cambios = np.flatnonzero(np.diff(conteos)) + 1
    eventos = []
    for i in (0, *cambios.tolist()):
        eventos += seguidor.muestra(senales_de_conteo(int(conteos[i])), i * MUESTRA_MS)
    return eventos + seguidor.cerrar(len(conteos) * MUESTRA_MS)


def episodios_orientacion(activos_por_tipo: dict[str, np.ndarray]) -> list[dict]:
    """Como `episodios`, con una serie booleana por tipo; llama al seguidor solo donde cambia alguna."""
    seguidor = Seguidor(max_hueco_ms=None)
    series = list(activos_por_tipo.items())
    largo = len(series[0][1])
    cambia = np.zeros(max(largo - 1, 0), dtype=bool)
    for _, serie in series:
        cambia |= np.diff(serie.astype(np.int8)) != 0
    eventos = []
    for i in (0, *(np.flatnonzero(cambia) + 1).tolist()):
        eventos += seguidor.muestra([tipo for tipo, serie in series if serie[i]], i * MUESTRA_MS)
    return eventos + seguidor.cerrar(largo * MUESTRA_MS)


def activos_orientacion(yaw: np.ndarray, pitch: np.ndarray, mirada: np.ndarray, *,
                        umbral_mirada_grados: float) -> dict[str, np.ndarray]:
    """`nuevaLineaBase` + `clasificar` de web/camara.js sobre ángulos estimados (la última dimensión
    es el tiempo). La línea base es la mediana de las primeras 60 muestras, que no se clasifican."""
    def delta(x):
        return x - np.median(x[..., :MUESTRAS_BASE], axis=-1, keepdims=True)
    d_yaw, d_pitch, d_mirada = delta(yaw), delta(pitch), delta(mirada)
    cabeza = (np.abs(d_yaw) > YAW_GRADOS) | (d_pitch > PITCH_ARRIBA_GRADOS)
    de_frente = (np.abs(d_yaw) <= CABEZA_FRONTAL_GRADOS) & (np.abs(d_pitch) <= CABEZA_FRONTAL_GRADOS)
    # De frente (≤ 10°) ya excluye la cabeza girada (> 30° o > 20°): la mirada solo cuenta así (M-02).
    fuera = de_frente & (np.abs(d_mirada) > umbral_mirada_grados)
    cabeza[..., :MUESTRAS_BASE] = False
    fuera[..., :MUESTRAS_BASE] = False
    return {"cabeza_girada": cabeza, "mirada_fuera": fuera}


def _marcada(eventos: list[dict], politica, regla: str) -> bool:
    """¿La sesión alerta por `regla` (R8) o, para R7, R9 y R10, muestra al menos un episodio ≥ N en
    el contexto? Es el mismo criterio que la alerta tenía antes de pasar a solo contexto."""
    vista = {"session_id": "simulada", "exercise_id": None, "artifact": None, "transcript": [],
             "integridad": {"eventos": [registrar({}, e, ts=AHORA).model_dump() for e in eventos]}}
    inf = informe(vista, politica=politica)
    if regla in {"R7_rostro_ausente", "R9_cabeza_girada", "R10_mirada_fuera"}:  # contexto desde el 20 y 21/11
        return regla.lower() in inf["contexto"]
    return any(a["regla"] == regla for a in inf["alertas"])


def _por_umbral(sesiones: list[list[dict]], grupos: list[str], regla: str, campo: str,
                valores: tuple[int, ...], semilla: int) -> dict:
    """`tasa_alertas` por umbral (s) de la `Politica`; el primer grupo es el privilegiado."""
    privilegiado, no_privilegiado = dict.fromkeys(grupos)
    out = {}
    for n in valores:
        politica = replace(POLITICA, **{campo: n})
        alertadas = [_marcada(e, politica, regla) for e in sesiones]
        out[str(n)] = tasa_alertas(alertadas, grupos, privileged=privilegiado,
                                   unprivileged=no_privilegiado, seed=semilla)
    return out


def menor(tabla: dict) -> int | None:
    """El menor umbral con límite inferior del DIR ≥ 0.80; None si ninguno, o si en ese umbral
    no alertó nadie (sin alertas, un DIR de 1 no dice nada del sesgo)."""
    return next((int(n) for n, c in tabla.items()
                 if any(c["tasa_alerta"].values()) and c["dir_sin_alerta"]["ci_low"] >= 0.8), None)


def simular(
    fallo_por_grupo: dict[str, float], *, n_por_grupo: int = 200, minutos: int = 60,
    persistencia: float = 0.9, miradas_por_hora: float = 6, mirada_media_s: float = 4,
    umbrales: tuple[int, ...] = (5, 10, 20), semilla: int = SEMILLA_INTEGRIDAD,
    fondo_por_hora: dict[str, float] | None = None, fondo_media_s: float = 2,
    umbrales_r8: tuple[int, ...] = (2, 3, 5),
) -> dict:
    rng = np.random.default_rng(semilla)
    muestras = minutos * 60_000 // MUESTRA_MS
    grupos, sesiones = [], []
    for grupo, p in fallo_por_grupo.items():
        ve_rostro = ~(_fallos(rng, n_por_grupo, muestras, p, persistencia)
                      | _intervalos(rng, n_por_grupo, muestras, miradas_por_hora, mirada_media_s))
        conteos = ve_rostro.astype(np.int8)
        if fondo_por_hora:
            conteos += _intervalos(rng, n_por_grupo, muestras, fondo_por_hora[grupo], fondo_media_s)
        sesiones += [episodios(fila) for fila in conteos]
        grupos += [grupo] * n_por_grupo
    # "a" (detector sin fallos) es el privilegiado y "b" el otro.
    r7 = _por_umbral(sesiones, grupos, "R7_rostro_ausente", "r7_ausencia_s", umbrales, semilla)
    r8 = _por_umbral(sesiones, grupos, "R8_mas_de_un_rostro", "r8_multiples_s", umbrales_r8, semilla)

    resultado = {
        "parametros": {"fallo_por_grupo": fallo_por_grupo, "n_por_grupo": n_por_grupo, "minutos": minutos,
                       "persistencia": persistencia, "miradas_por_hora": miradas_por_hora,
                       "mirada_media_s": mirada_media_s, "fondo_por_hora": fondo_por_hora,
                       "fondo_media_s": fondo_media_s, "muestra_ms": MUESTRA_MS,
                       "episodio_min_ms": EPISODIO_MIN_MS, "semilla": semilla},
        # R8 es la alerta: `tasa_alerta` y DIR de «sin alerta» por umbral K (s).
        "r8": r8,
        "k_r8_sin_sesgo": menor(r8),
        # R7 ya no alerta: `tasa_alerta` es aquí la tasa de sesiones con al menos una ausencia ≥ N
        # en el contexto del evaluador. Se conserva como evidencia de la degradación.
        "r7_descriptivo": r7,
        "n_r7_sin_sesgo": menor(r7),
    }
    return resultado


def _ar1(rng: np.random.Generator, n: int, muestras: int, sigma: float, rho: float) -> np.ndarray:
    """Ruido AR(1) estacionario por sesión: e_t = ρ·e_{t−1} + sqrt(1 − ρ²)·σ·z."""
    z = rng.standard_normal((n, muestras)) * sigma
    e = np.empty_like(z)
    e[:, 0] = z[:, 0]
    escala = math.sqrt(1 - rho ** 2)
    for i in range(1, muestras):
        e[:, i] = rho * e[:, i - 1] + escala * z[:, i]
    return e


def simular_orientacion(
    sigma_pose: dict[str, float], sigma_mirada: dict[str, float], *, n_por_grupo: int = 200,
    minutos: int = 60, persistencia: float = 0.9, giros_por_hora: float = 6,
    giro_media_s: float = 4, miradas_por_hora: float = 6, mirada_media_s: float = 4,
    arriba_por_hora: float = 2, arriba_media_s: float = 6, umbral_mirada_grados: float = 20,
    umbrales_r9: tuple[int, ...] = (5, 10, 20), umbrales_r10: tuple[int, ...] = (5, 10, 20),
    semilla: int = SEMILLA_INTEGRIDAD,
) -> dict:
    """R9 y R10 a 2 Hz. Los comportamientos honestos (giros de cabeza de 35°, miradas de reojo de
    25° solo con los ojos y mirar arriba con la cabeza, +25° de pitch) son los mismos intervalos de
    Poisson para todos los grupos; solo cambia el σ del error. Siempre hay una persona en cuadro."""
    rng = np.random.default_rng(semilla)
    muestras = minutos * 60_000 // MUESTRA_MS
    giro = _intervalos(rng, n_por_grupo, muestras, giros_por_hora, giro_media_s)
    reojo = _intervalos(rng, n_por_grupo, muestras, miradas_por_hora, mirada_media_s)
    arriba = _intervalos(rng, n_por_grupo, muestras, arriba_por_hora, arriba_media_s)
    grupos, sesiones = [], []
    for grupo in sigma_pose:
        def estimado(verdadero, sigma, grupo=grupo):
            return verdadero + _ar1(rng, n_por_grupo, muestras, sigma[grupo], persistencia)
        activos = activos_orientacion(estimado(35.0 * giro, sigma_pose),
                                      estimado(25.0 * arriba, sigma_pose),
                                      estimado(25.0 * reojo, sigma_mirada),
                                      umbral_mirada_grados=umbral_mirada_grados)
        sesiones += [episodios_orientacion({t: serie[fila] for t, serie in activos.items()})
                     for fila in range(n_por_grupo)]
        grupos += [grupo] * n_por_grupo
    r9 = _por_umbral(sesiones, grupos, "R9_cabeza_girada", "r9_cabeza_s", umbrales_r9, semilla)
    r10 = _por_umbral(sesiones, grupos, "R10_mirada_fuera", "r10_mirada_s", umbrales_r10, semilla)
    return {
        "parametros": {"sigma_pose": sigma_pose, "sigma_mirada": sigma_mirada,
                       "n_por_grupo": n_por_grupo, "minutos": minutos, "persistencia": persistencia,
                       "giros_por_hora": giros_por_hora, "giro_media_s": giro_media_s,
                       "miradas_por_hora": miradas_por_hora, "mirada_media_s": mirada_media_s,
                       "arriba_por_hora": arriba_por_hora, "arriba_media_s": arriba_media_s,
                       "umbral_mirada_grados": umbral_mirada_grados, "muestra_ms": MUESTRA_MS,
                       "min_ms": MIN_MS, "semilla": semilla},
        "r9": r9, "k_r9_sin_sesgo": menor(r9),
        "r10": r10, "k_r10_sin_sesgo": menor(r10),
    }


def evaluar_regla(estres: dict, balanceado: dict, *, k_vigente: float = 10,
                  tasa_max: float = TASA_HONESTA_MAX) -> dict:
    """Regla de degradación (ADR-P21v2, Decisión 4): (a) algún K deja el límite inferior del DIR
    ≥ 0.80 en el estrés; (b) la mayor tasa de alerta por grupo en el balanceado, al K vigente,
    supera `tasa_max`. Se degrada a contexto si no se cumple (a) o si se cumple (b). Un K sin
    alertas sí pasa (a): no alertar a nadie no castiga a ningún grupo. `k_sin_sesgo` (de `menor`,
    que exige alguna alerta) es solo informativo."""
    tasa = max(balanceado[str(int(k_vigente))]["tasa_alerta"].values())
    a = any(c["dir_sin_alerta"]["ci_low"] >= 0.8 for c in estres.values())
    b = tasa > tasa_max
    return {"k_sin_sesgo": menor(estres), "condicion_a_dir": a, "tasa_honesta": tasa,
            "condicion_b_tasa": b, "degradar": not a or b}


def peor_de(por_umbral: dict[str, dict]) -> dict:
    """Agrega `evaluar_regla` de los umbrales de la mirada: manda el peor (M-04). (a) tiene que
    cumplirse en todos; (b) basta en uno."""
    ks = [u["k_sin_sesgo"] for u in por_umbral.values()]
    a = all(u["condicion_a_dir"] for u in por_umbral.values())
    b = any(u["condicion_b_tasa"] for u in por_umbral.values())
    return {"k_sin_sesgo": None if None in ks else max(ks), "condicion_a_dir": a,
            "tasa_honesta": max(u["tasa_honesta"] for u in por_umbral.values()),
            "condicion_b_tasa": b, "degradar": not a or b}


def _orientacion(**kwargs) -> dict:
    """Los 4 escenarios con cada umbral de la mirada, y las condiciones (a) y (b) de R9 y R10."""
    escenarios = {}
    for nombre, esc in ESCENARIOS_ORIENTACION.items():
        extra = {k: v for k, v in esc.items() if k not in ("sigma_pose", "sigma_mirada")}
        escenarios[nombre] = {str(g): simular_orientacion(esc["sigma_pose"], esc["sigma_mirada"],
                                                          umbral_mirada_grados=g, **extra, **kwargs)
                              for g in UMBRALES_MIRADA_GRADOS}
    base = str(UMBRALES_MIRADA_GRADOS[0])  # R9 no depende del umbral de la mirada
    r9 = evaluar_regla(escenarios[ESCENARIO_R9][base]["r9"],
                       escenarios[ESCENARIO_HONESTO][base]["r9"],
                       k_vigente=POLITICA.r9_cabeza_s, tasa_max=TASA_HONESTA_MAX)
    por_umbral = {str(g): evaluar_regla(escenarios[ESCENARIO_R10][str(g)]["r10"],
                                        escenarios[ESCENARIO_HONESTO][str(g)]["r10"],
                                        k_vigente=POLITICA.r10_mirada_s, tasa_max=TASA_HONESTA_MAX)
                  for g in UMBRALES_MIRADA_GRADOS}
    r10 = peor_de(por_umbral)
    return {
        "fuente": "simulacion",
        "limite": "Simulación sin personas y con escenarios supuestos: no hay medición de la "
                  "orientación con participantes. Ningún DIR de aquí es «del piloto».",
        "alertas": ["R8_mas_de_un_rostro", "R9_cabeza_girada", "R10_mirada_fuera"],
        "tasa_honesta_max": TASA_HONESTA_MAX,
        "umbrales_mirada_grados": list(UMBRALES_MIRADA_GRADOS),
        "regla_degradacion": "degradar = no (a) o (b); (a) algún K de {5, 10, 20} s deja el límite "
                             "inferior del DIR de «sin alerta» ≥ 0.80 en el estrés; (b) la mayor "
                             "tasa por grupo en el balanceado, al K vigente, supera tasa_honesta_max",
        "r9": {"k_vigente": POLITICA.r9_cabeza_s, "escenario": ESCENARIO_R9,
               "escenario_honesto": ESCENARIO_HONESTO, **r9},
        "r10": {"k_vigente": POLITICA.r10_mirada_s, "escenario": ESCENARIO_R10,
                "escenario_honesto": ESCENARIO_HONESTO, **r10, "por_umbral_mirada": por_umbral},
        "supuestos": {
            "pose": "Face Mesh V2: error de los landmarks de 2.49 % a 2.90 % de la distancia "
                    "interocular por tono Fitzpatrick (×1.165); model card en "
                    "https://huggingface.co/litert-community/MediaPipe-FaceLandmarker",
            "mirada": "Akgül, Şahin y Kalkan (2026), IEEE FG, doi:10.1109/FG67764.2026.11557007: "
                      "10.39° frente a 11.76° (×1.13)",
            "gafas_luz": "sin dato publicado (gafas y poca luz): cota de estrés",
            "geometria": "pantalla ~19° al borde; 30 cm fuera a 50 cm, ~43° (umbrales 20, 30 y 40°)",
            "comportamiento_honesto": "igual en todos los grupos: giros de cabeza |yaw| = 35°, "
                                      "miradas de reojo de 25° solo con los ojos y mirar arriba "
                                      "con pitch +25°; tasas y duraciones supuestas",
            "grupos": "«a» y «b» son etiquetas de simulación; nunca se infiere el tono de piel (L11)",
        },
        "escenarios": escenarios,
    }


def _json_finito(valor):
    if isinstance(valor, float) and not math.isfinite(valor):
        return None
    if isinstance(valor, dict):
        return {k: _json_finito(v) for k, v in valor.items()}
    if isinstance(valor, list | tuple):
        return [_json_finito(v) for v in valor]
    return valor


def main(salida: Path = SALIDA, **kwargs) -> dict:
    escenarios = {}
    for nombre, esc in ESCENARIOS.items():
        extra = {k: v for k, v in esc.items() if k != "fallo"}
        escenarios[nombre] = simular(esc["fallo"], **extra, **kwargs)
    resultado = _json_finito({
        "fuente": "simulacion",
        "politica": VERSION_POLITICA,
        "limite": "Simulación sin personas: H3 de la cámara no tiene medición con participantes en el "
                  "Seminario 1 (BQ-2). Ningún DIR de aquí es «del piloto».",
        "supuestos_model_card": {
            "url": MODEL_CARD,
            "recall_por_tono_de_piel": "94.7-100 % (5 grupos Fitzpatrick, 75 imágenes por grupo)",
            "recall_por_subregion": "92.5-100 %",
            "peor_caso": "fallo de 13 % = cota inferior del IC 95 % del recall con 75 imágenes",
            "persona_al_fondo": "tasas por grupo supuestas, sin dato publicado",
        },
        "alerta": "R8_mas_de_un_rostro",
        "r8": {"k_vigente": POLITICA.r8_multiples_s, "escenario": ESCENARIO_PARA_K,
               "k_sin_sesgo": escenarios[ESCENARIO_PARA_K]["k_r8_sin_sesgo"],
               "k_sin_sesgo_por_escenario": {k: v["k_r8_sin_sesgo"] for k, v in escenarios.items()}},
        "r7": {"estado": "solo contexto desde el 20/11/2026: no alerta ni manda a revisión humana",
               "n_contexto": POLITICA.r7_ausencia_s, "escenario_de_la_decision": ESCENARIO_PARA_N,
               "n_sin_sesgo": escenarios[ESCENARIO_PARA_N]["n_r7_sin_sesgo"],
               "n_sin_sesgo_por_escenario": {k: v["n_r7_sin_sesgo"] for k, v in escenarios.items()}},
        "escenarios": escenarios,
        "orientacion": _orientacion(**kwargs),
    })
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(json.dumps(resultado, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                      encoding="utf-8")
    return resultado


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simular", action="store_true", help="Corre todos los escenarios (por defecto)")
    parser.add_argument("--salida", type=Path, default=SALIDA)
    parser.add_argument("--n-por-grupo", type=int, default=200)
    args = parser.parse_args()
    inicio = time.perf_counter()
    r = main(args.salida, n_por_grupo=args.n_por_grupo)
    print(f"{args.salida}; R8 k_sin_sesgo={r['r8']['k_sin_sesgo_por_escenario']}; "
          f"R7 (contexto) n_sin_sesgo={r['r7']['n_sin_sesgo_por_escenario']}; "
          f"{time.perf_counter() - inicio:.1f} s")
    for regla in ("r9", "r10"):
        o = r["orientacion"][regla]
        print(f"{regla.upper()}: k_sin_sesgo={o['k_sin_sesgo']}; tasa_honesta={o['tasa_honesta']:.3f}; "
              f"condicion_a_dir={o['condicion_a_dir']}; condicion_b_tasa={o['condicion_b_tasa']}; "
              f"degradar={o['degradar']}")
