# Activos de terceros servidos en local (`/app/vendor/`)

Nada de la página del candidato se carga desde otro origen (C3 de `docs/specs/camara_legal.md`). Cada archivo se sirve **byte a byte** como lo publica su origen: no se parchea, y `tests/test_frontend.py::test_vendor_coincide_con_su_manifiesto` compara el sha256 de cada uno con esta tabla. `.gitattributes` marca `web/vendor/**` como `-text` para que `core.autocrlf` no cambie los fines de línea.

Descargados el 20/11/2026 (hora de Perú) en una carpeta temporal fuera del repo; el modelo de FaceLandmarker, el 21/11/2026. **Única excepción al «byte a byte»:** `face_landmarker_sin_blendshapes.task` es un reempaquetado del oficial sin un miembro (los que quedan sí son byte a byte); ver «Reempaquetado sin blendshapes».

| Archivo | Versión | Origen | sha256 | Licencia |
|---|---|---|---|---|
| `mediapipe/vision_bundle.mjs` | `@mediapipe/tasks-vision` 1.2.3 | tarball de npm (ver abajo), `package/vision_bundle.mjs` | `fb0c02c296f44ce0cc324ba16bd646d8773eb4a7847db4019cc4d0430db7a9b5` | Apache-2.0 |
| `mediapipe/wasm/vision_wasm_internal.js` | `@mediapipe/tasks-vision` 1.2.3 | tarball de npm, `package/wasm/vision_wasm_internal.js` | `2aa5fd3fdd3d8208cd7587df0bb19fb6925c4ea16a76dd025aedc1f64d6a6309` | Apache-2.0 |
| `mediapipe/wasm/vision_wasm_internal.wasm` | `@mediapipe/tasks-vision` 1.2.3 | tarball de npm, `package/wasm/vision_wasm_internal.wasm` (14 665 716 bytes) | `225bc06c0f51a9cf31fea0e9e0b0243e9e01fb5ef332cc1a7fa6656dbdfdaabf` | Apache-2.0 |
| `mediapipe/blaze_face_short_range.tflite` | BlazeFace short-range float16, versión 1 | https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite (229 746 bytes, igual al ADR-P21) | `b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f` | Apache-2.0 (model card) |
| `mediapipe/face_landmarker_sin_blendshapes.task` | derivado de `face_landmarker` float16 v1, sin `face_blendshapes.tflite` (reempaquetado el 21/11/2026; ver «Reempaquetado sin blendshapes») | https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task, reempaquetado sin un miembro (2 803 152 bytes) | `09e7e405e5df0812de6224ea70e53f282122903821ab4112a63abcf13c1e0c35` | Apache-2.0 (model cards de Face Mesh V2 y BlazeFace) |
| `mediapipe/LICENSE` | rama `master` del 20/11/2026 | https://raw.githubusercontent.com/google-ai-edge/mediapipe/master/LICENSE | `8707eef0533987efc5b155d64761eeb6e20793f50b9bd1a68dad1cf4719d0ed8` | texto de Apache-2.0 |
| `marked.min.js` | `marked` 12.0.2 | tarball de npm, `package/marked.min.js` (idéntico byte a byte al de `cdn.jsdelivr.net/npm/marked@12.0.2/marked.min.js`) | `15fabce5b65898b32b03f5ed25e9f891a729ad4c0d6d877110a7744aa847a894` | MIT |
| `marked.LICENSE` | `marked` 12.0.2 | tarball de npm, `package/LICENSE.md` | `8e3a3f82f59a60958f56ca08f445647c32a4733dc7ca6c2c46f6eb898471ab9c` | texto de MIT |

## Contraste con npm

El sha256 de cada archivo de npm sale del tarball, y el tarball se verificó contra el `integrity` (sha512) que publica el registro antes de extraerlo:

| Paquete | Tarball | `integrity` del registro = sha512 del tarball descargado |
|---|---|---|
| `@mediapipe/tasks-vision@1.2.3` | https://registry.npmjs.org/@mediapipe/tasks-vision/-/tasks-vision-1.2.3.tgz | `sha512-sxJyfhbN+EamexhaaCmUlw7v8vWWMum7VDsORe6d4c8Dk/xlI4qiIgoSw9cE9hpvYhVRRVLIA8y605FbqWkNeQ==` (coincide) |
| `marked@12.0.2` | https://registry.npmjs.org/marked/-/marked-12.0.2.tgz | `sha512-qXUm7e/YKFoqFPYPa3Ukg9xlI5cyAtGmyEIzMfW//m6kXwCy2Ps9DYf5ioijFKQ8qyuscrHoY04iJGctu2Kg0Q==` (coincide) |

Para repetirlo: `curl -LO <tarball>`, `openssl dgst -sha512 -binary <tgz> | base64`, extraer y `sha256sum`.

## Reempaquetado sin blendshapes

El `face_landmarker.task` oficial trae un submodelo de expresiones (`face_blendshapes.tflite`) que MediaPipe crea aunque `outputFaceBlendshapes` sea `false`: la opción solo desconecta la salida (B-01 de `docs/auditoria_diseno_camara_v2_21nov.md`). Los coeficientes de expresión son un dato emocional, así que el `.task` vendorizado **no trae ese miembro**: no se pueden calcular (ADR-P21v2, Decisión 1, en `docs/Plan_Arquitectura.md` §2.11). No se reemplaza por el oficial.

Original: `face_landmarker.task` float16 v1, 3 758 596 bytes, sha256 `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff` (comprobado al descargarlo el 21/11/2026). El derivado es un zip sin compresión con 3 de sus 4 miembros, idénticos byte a byte:

| Bytes | Miembro | sha256 |
|---|---|---|
| 229 746 | `face_detector.tflite` | `b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f` (= `blaze_face_short_range.tflite`) |
| 2 553 590 | `face_landmarks_detector.tflite` | `c7d54204ce0448474c7f3fa9af494787c0965cbdd6f20fc72867e43046bd43d5` |
| 19 376 | `geometry_pipeline_metadata_landmarks.binarypb` | `bdbcda96dfcb7da883da124aaa2c55dee49770d934f0fcc71747f8c21bdc75b4` |
| 955 312 | *(quitado)* `face_blendshapes.tflite` | `4f36dded049db18d76048567439b2a7f58f1daabc00d78bfe8f3ad396a2d2082` |

(La tabla empieza por los bytes para que `test_vendor_coincide_con_su_manifiesto` no lea los miembros como archivos servidos.)

Script (Python 3.12, solo stdlib), corrido con `python -I reempaquetar.py face_landmarker.task face_landmarker_sin_blendshapes.task` en una carpeta temporal fuera del repo. Da 2 803 152 bytes y sha256 `09e7e405e5df0812de6224ea70e53f282122903821ab4112a63abcf13c1e0c35` (con 3.12.10 y con 3.12.13). Si no coincide, no se vendoriza:

```python
import sys, zipfile
MIEMBROS = ("face_detector.tflite", "face_landmarks_detector.tflite",
            "geometry_pipeline_metadata_landmarks.binarypb")
with zipfile.ZipFile(sys.argv[1]) as z, zipfile.ZipFile(sys.argv[2], "w") as d:
    for nombre in MIEMBROS:
        info = zipfile.ZipInfo(nombre, date_time=(1980, 1, 1, 0, 0, 0))
        info.compress_type = zipfile.ZIP_STORED
        d.writestr(info, z.read(nombre))
```

`tests/test_frontend.py::test_el_modelo_no_trae_blendshapes` falla si el `.task` trae otro miembro o si su detector deja de ser el de la v1.

**Aviso esperado en la consola con el nivel «orientacion»:** «Read-only tensor #19 (channel_padding/Paddings) has an unaligned buffer … copying to an aligned heap buffer». Con `ZIP_STORED` y sin relleno, los datos de `face_detector.tflite` empiezan en el byte 50 del zip (50 mod 4 = 2), así que TFLite copia ese tensor a memoria alineada: cuesta una copia al cargar, no cambia el resultado. **No se corrige:** alinear los miembros cambiaría el sha256 que fija el ADR-P21v2. Con el nivel «rostros» (el `.tflite` suelto) no aparece. Observado en Chromium headless el 21/11/2026.

## Licencias

- `@mediapipe/tasks-vision`: `license: "Apache-2.0"` en el registro de npm. El tarball **no trae** el archivo LICENSE, así que `mediapipe/LICENSE` se tomó del repositorio oficial en GitHub (`google-ai-edge/mediapipe`). Ese repositorio no tiene NOTICE (la URL `.../master/NOTICE` respondió 404 el 20/11/2026).
- Modelo BlazeFace short-range: Apache-2.0 según su model card, https://storage.googleapis.com/mediapipe-assets/MediaPipe%20BlazeFace%20Model%20Card%20(Short%20Range).pdf (enlazado desde https://developers.google.com/edge/mediapipe/solutions/vision/face_detector). El model card deja **fuera de alcance** los rostros girados más de 45°, a más de 2 m y «any form of surveillance or identity recognition» (pregunta 7 al abogado, `docs/specs/camara_legal.md` §4).
- Modelo FaceLandmarker (`face_landmarker_sin_blendshapes.task`): Apache-2.0 según los model cards de Face Mesh V2 y BlazeFace (https://huggingface.co/litert-community/MediaPipe-FaceLandmarker). Dejan **fuera de alcance** «Any form of surveillance or identity recognition» y «AR entertainment», y no son aptos para «human life-critical decisions» (pregunta 17 al abogado, `docs/specs/camara_v2_legal.md` §6).
- `marked`: MIT (`marked.LICENSE`).

## Aviso: el bundle de MediaPipe intenta enviar métricas a Google

`vision_bundle.mjs` 1.2.3 crea en cada `FaceDetector.createFromOptions` **o `FaceLandmarker.createFromOptions`** un registrador que cada 60 s hace `POST https://odml.pa.googleapis.com/v1/log` con métricas de uso (sin imágenes). No se puede apagar con la API pública. **No se parchea** el bundle, para que su sha256 siga igual al de npm; lo bloquea la cabecera `Content-Security-Policy: connect-src 'self'` que `src/nomos/api/main.py` pone en todas las respuestas (BQ-1 de `docs/auditoria_camara_20261119.md`; lo prueba `test_cabeceras_de_seguridad_en_app`). En la consola del navegador queda **una** violación de `connect-src` hacia `odml.pa.googleapis.com`: es la esperada.

## Qué no se copió

Del tarball de MediaPipe solo se usan los tres archivos de arriba. No se copian `vision_bundle.cjs`, `vision_bundle.js`, los `.map` ni `vision_wasm_module_internal.*`. Sin el `.map`, las herramientas de desarrollo avisan que falta el mapa de fuentes: no afecta a la página.
