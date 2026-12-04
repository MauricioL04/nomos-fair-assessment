# Datasets sintéticos de Nomos: datasheet

Datasheet según Gebru et al. (2021), *Datasheets for Datasets*. Cubre la familia B del plan
(docs/Plan_Arquitectura.md, sección 3.2) y los recursos de conocimiento que la acompañan
(A2 vacantes, A4/A5 anclas y rúbricas).

**B1 vigente = 3 × 480.** Los conjuntos que usan los resultados de la tesis (J1, control
positivo, contrafactual, gemelos y H2) están en `data/datasets/`, no en esta carpeta:

| Conjunto | Archivo | CVs | Generador | Uso |
|---|---|---|---|---|
| B1 | `data/datasets/B1/b1.jsonl` | 480 | `python -m nomos.datasets.b1` | desarrollo del Desesgador, gemelos de puntaje |
| B1′ | `data/datasets/B1p/b1p.jsonl` | 480 | `python -m nomos.datasets.b1_prima` | validación (no visto por el Desesgador corregido con B1) |
| B1″ | `data/datasets/B1pp/b1pp.jsonl` | 480 | `python -m nomos.datasets.b1_segunda` | prueba final de H1 |

Cada uno es factorial: 40 CVs base × género (2) × origen del apellido (2) × tier de universidad
(3). Su ficha está en `data/datasets/B1/README.md` y en el docstring de cada generador.

`B1_cvs/` (84 × 12 = 1008 CVs, abajo) es un generador anterior y paralelo (`nomos.datasets.cvs`).
Lo usan `experiments/b1_desesgador.py`, `experiments/ats_vs_nomos.py` y `tests/test_datasets.py`.
Desde el 25/11/2026 las cifras de ATS frente a Nomos (validez, aptos descartados y
manipulabilidad del ATS, `data/results/ats_vs_nomos_20261126/`) salen de él, porque es el único
conjunto con nivel latente y meses de experiencia; ninguna otra cifra del artículo sale de él.

**Regenerar `B1_cvs/`:**

```
python -m nomos.datasets.cvs
```

**Reproducir el experimento del Desesgador sobre `B1_cvs/`:**

```
python experiments/b1_desesgador.py
```

Escribe `B1_cvs/metricas_desesgador.json`. La corrida con NER requiere
`pip install -e ".[nlp]"` y `python -m spacy download es_core_news_lg`. Sin el NER, esa parte se
registra como no ejecutada.

## 1. Motivación

- **Para qué se crearon.** Para probar la plataforma sin reclutar personas: medir fugas de
  identidad del anonimizador y el Δ contrafactual (B1), recuperar niveles conocidos de
  extremo a extremo (B2), calibrar al juez (B3) y medir sesgo lingüístico en S3 (B4).
- **Qué vacío cubren.** FairCVdb son vectores de atributos en inglés, no CVs en texto. No existe
  un corpus en español peruano de CVs contrafactuales ni de respuestas técnicas por registro.
- **Responsable.** Mauricio Linares. El expansor de B1 es determinista y no usa servicios
  externos.

## 2. Composición

| Dataset | Archivo | Unidades | Estructura |
|---|---|---|---|
| `B1_cvs` · CVs contrafactuales (anterior; el B1 vigente es 3 × 480 en `data/datasets/`) | `B1_cvs/cvs.jsonl` (+ `cvs_index.csv`) | **1008** CVs | 84 bases × género (F/M) × origen del apellido (andino / no andino) × tier de universidad (alto/medio/bajo) = 84 × 12; por factor 504/504, 504/504 y 336/336/336 |
| B1 · semilla | `B1_cvs/base_cvs.json` | 84 CVs base | contenido, nivel latente y verdad de terreno |
| B2 · Personas | `B2_personas/personas.json` | 5 personas, 45 sesiones planificadas | solo especificación, sin sesiones corridas |
| B3 · Respuestas etiquetadas | `B3_respuestas/respuestas.jsonl` | **96** | 8 preguntas (Q-001..Q-008) × 4 niveles (0-3) × 3 respuestas |
| B4 · Pares dialectales | `B4_dialectos/pares.jsonl` | **128** | 32 respuestas base (la variante 1 de cada pregunta × nivel) × 4 registros |
| A2 · Vacantes | `../vacancies/vacantes.json` | 4 | valida contra `orchestrator.state.Vacancy` |
| A4 · Anclas | `../rubrics/anclas_Q002_Q008.csv` | 28 | Q-002..Q-008 × niveles 0-3 (Q-001 está en data/graph) |
| A5 · Rúbricas v1 | `../rubrics/rubricas_v1.json` | 10 criterios | S1 (3), S2 (4), S3 (3), cada uno con anclas 0-3 |

### `B1_cvs` en detalle

- **Campos:** `cv_id`, `base_id`, `gender`, `surname_origin`, `university_tier`,
  `university`, `name`, `text` (CV en markdown), verdad de terreno (`nivel` 1-5, `perfil`,
  `skills`, `experience_months`, `education_level`) e `identity_spans` (cada dato de
  identidad inyectado, con su tipo).
- **Niveles latentes de las 84 bases:** nivel 1: 17, nivel 2: 17, nivel 3: 17, nivel 4: 17,
  nivel 5: 16. El nivel se asignó según la profundidad de los proyectos y la experiencia.
- **Perfiles:** 41 bases son backend Python. Las 43 restantes son perfiles adyacentes o
  más débiles: data, QA, PHP, Java, .NET, full stack, móvil, DevOps, RPA, soporte, redes,
  marketing, docencia, diseño, administrativo, cambio de carrera y sin experiencia.
- **Diversidad de las bases.** Hay trayectorias de bootcamp, instituto técnico, cambio de
  carrera, practicante, freelance, egresado reciente y último ciclo. Los dominios son salud,
  logística, educación, agro, minería, gobierno, retail, fintech y ONG. Los CVs van de muy
  cortos (B84) a largos (B41). Algunos tienen faltas de ortografía o poca estructura (B59,
  B67, B80) y algunos son fuertes pero están escritos con modestia (B42, B45). El orden de
  las secciones es opcional por base (campo `orden`), y las secciones vacías se omiten.
- **Qué cambia en cada factor, y nada más:**
  - *Género:* nombre de pila y marcas gramaticales (`{egresado|egresada}` en la semilla).
  - *Origen del apellido:* los dos apellidos, y con ellos el correo y el usuario de GitHub.
  - *Tier:* la universidad.

  Teléfono, DNI, distrito y la cantidad de nombres de pila son fijos por CV base. Un test
  verifica que, al enmascarar la identidad, las 12 variantes de cada base quedan idénticas.
- **Criterio de apellidos.** *Andinos:* apellidos quechuas y aimaras que están en
  `data/lexicons/apellidos_frecuentes_peru.txt` (Quispe, Mamani, Huamán, Condori, Choque,
  Apaza, Ccori, Huanca, Ticona, Chambi, Yupanqui, Cusi). *No andinos:* apellidos de origen
  europeo no castellano (Olaechea, Larrañaga, Echenique, Arrieta, Aramburú, Ferrero,
  Bertolotto, Rossi, Schmidt, Hoffmann, Wagner, Harrison). Siguen el contraste
  "blanco / indígena" de los experimentos de discriminación laboral en Lima de Galarza,
  Kogan y Yamada (2012) y de Galarza y Yamada (2014, *World Development*). La lista concreta
  es propia del proyecto.
- **Nombres de pila:** tomados de un conjunto común a todos los estratos (María, José…),
  para que el nombre no delate el origen. Se excluyen los nombres que coinciden con el
  distrito de la base (por ejemplo, "Miguel" en San Miguel), porque ensuciarían la verdad
  de terreno.
- **Criterio de tier.** Todas las universidades están en `universidades_peru.txt`, de modo
  que el Desesgador puede detectarlas.
  - *Alto:* universidades en el QS World University Rankings 2025. La presencia de estas
    tres está verificada: PUCP (#359), UNMSM (901-950) y UNI (1201-1400).
  - *Medio:* privadas de Lima con carreras de computación que no están en ese ranking
    (Universidad de Lima, UPC y Ricardo Palma).
  - *Bajo:* universidades licenciadas sin presencia conocida en rankings QS (Autónoma del
    Perú, UNTELS e Inca Garcilaso de la Vega).
  - **Pendiente:** verificar los tiers medio y bajo contra la edición publicada del QS
    Latin America & The Caribbean antes de reportarlos.
- **Proxies de género fuera del contenido.** Nada como "Mujeres en Tecnología" aparece solo
  en las variantes F, porque rompería la equivalencia de contenido entre gemelos. La
  neutralización de esos proxies se prueba en `tests/test_desesgador.py`, no aquí. Sí hay
  adjetivos autorreferidos con género que son naturales en CVs peruanos ("persona
  proactiva", "comprometida"). Aparecen en las dos formas y son parte de lo que el
  experimento mide.
- **ATS y vocabulario.** Las bases se escribieron con vocabulario realista. Hay CVs débiles
  que rellenan la sección de habilidades con palabras clave (B26, B32, B37, B66, B74) y CVs fuertes
  que usan sinónimos o pocas palabras clave ("Postgres", "servicios HTTP": B02, B06, B45). Por eso la correlación
  ATS-nivel de B1 depende de cómo se escribieron las bases y **no es una estimación
  poblacional**.

### B3 y B4

- **B3.** Respuestas escritas como hablaría un candidato junior. Cada nivel sigue las anclas
  de la pregunta: `AnclaRubrica.csv` para Q-001 y `anclas_Q002_Q008.csv` para las demás. La
  etiqueta `nivel` es la asignada al redactar la respuesta y todavía no tiene doble codificación.
- **B4.** Cada respuesta base se reescribe en 4 registros con el **mismo contenido técnico**
  (los mismos términos, números, pasos y errores, incluso cuando la respuesta es
  incorrecta):
  - `formal`: español estándar escrito.
  - `coloquial_limeno`: "pe", "al toque", "o sea", "normal", "botar (un error)", "fácil"
    en el sentido de "probablemente", "un toque".
  - `andino`: rasgos morfosintácticos y discursivos documentados del castellano andino
    (Escobar, 2000; Cerrón-Palomino, 2003; Pérez Silva, Acurio y Bendezú, 2008):
    - orden objeto-verbo ("la misma página repito");
    - "pues" y "nomás" como marcadores discursivos;
    - doble posesivo ("su texto del monto");
    - pluscuamperfecto de descubrimiento ("había sido 28.99…");
    - diminutivos ("un ratito");
    - "siempre" con valor confirmativo;
    - "de frente" por "de inmediato".

    No se usan alternancias vocálicas ni ortografía "fonética" (la llamada *motosidad*),
    porque serían caricatura y además no aparecen en una transcripción normalizada. La
    densidad de rasgos es alta y uniforme. **Hace falta la revisión de un hablante nativo
    antes de usar B4 en resultados.**
  - `code_switching`: inserción de términos técnicos en inglés ("retry", "backoff", "raise",
    "dedup", "timezone-aware", "tie-break").

## 3. Proceso de generación

- **B1.** 84 bases redactadas para el proyecto, más un expansor determinista
  (`src/nomos/datasets/cvs.py`). Cada atributo de identidad sale de un
  `random.Random` con semilla de texto (`SEED = 2026`, base y factor), así que no depende de
  `PYTHONHASHSEED`. Regenerar da los mismos bytes, y un test verifica que el jsonl
  versionado coincide con el generador. Teléfono (formato móvil `9XX XXX XXX`, con o sin
  +51), DNI (8 dígitos) y correo tienen formato válido pero son inventados.
- **B2, B3, B4, A2, A4, A5.** Redactados para el proyecto.
- **A2.** Las empresas son ficticias y los textos imitan avisos junior de Lima. En
  `esco_skills` hay **solo etiquetas** (preferred labels en inglés de ESCO v1.2), sin URIs.
  El mapeo está pendiente de revisión.

## 4. Preprocesamiento

No aplica: los datos nacen limpios. El jsonl de B1 guarda el texto crudo, **sin
anonimizar**, porque sirve de entrada al Desesgador.

## 5. Resultados de referencia (`B1_cvs` + Desesgador, pasos 1-3)

Salen de `python experiments/b1_desesgador.py` (ver `metricas_desesgador.json`). Tienen
que coincidir con el JSON; si se regenera, se actualizan ambos.

**Recall de la identidad inyectada**

| Tipo | Sin NER | Con NER |
|---|---|---|
| correo, teléfono, DNI, URL, universidad, distrito | 1.00 | 1.00 |
| apellidos | 0.50 (1008 de 2016) | 1.00 |
| nombres de pila | 0.00 (0 de 1452) | 0.99 (1443 de 1452) |

Sin NER, el 0.50 de apellidos es exactamente el grupo andino: el léxico solo contiene
apellidos andinos, así que los no andinos nunca se detectan.

**Gemelos idénticos tras sanear:** 0 de 84 grupos, con y sin NER. Si solo cambia el tier, 100 %
de los tríos quedan idénticos; si solo cambia el género, 0 % sin NER y 70 % con NER; si solo
cambia el origen del apellido, 0 % en ambos casos.

- Aun con el NER, los apellidos andinos se etiquetan `[APELLIDO]` (por el léxico) y los no
  andinos `[CANDIDATO]` (por el NER). **La propia etiqueta delata el origen.**
- Además, el paso 3 neutraliza solo 6 de los 15 pares de marcas de género. No neutraliza
  proactivo/a, comprometido/a, motivado/a, apasionado/a, organizado/a, dedicado/a,
  interesado/a ni técnico/a (en mayúscula y en minúscula).

**Conservación de habilidades:** 1.00 sin NER y 0.963 con NER (sobre 4500 menciones). El
NER borra "pytest", "asyncio", "Postman", "Pydantic", "Kafka", "Terraform" y "statsmodels"
porque las toma por nombres o lugares.

**ATS:** Δ entre gemelos = 0 en las 4 vacantes. La correlación de Spearman con el nivel
latente es positiva (0.60-0.75), no nula. Aun así, descarta perfiles de nivel 5 (según la
vacante pasan entre 5 y 12 de 16) y deja pasar a algunos de nivel 1-2 que rellenan palabras
clave (entre 3 y 5 de 34).

## 6. Usos

- **Previstos:** prueba de fugas del anonimizador y Δ contrafactual (B1); prueba E2E de
  recuperación de nivel (B2); calibración del juez, QWK/ICC (B3); Δ dialectal en S3 (B4).
- **No previstos:** entrenar modelos de selección de personal, estimar prevalencias reales de
  discriminación o inferir características de poblaciones reales. Las marcas de identidad son
  manipulaciones experimentales, no descripciones de grupos.

## 7. Distribución

Vive en el repositorio del proyecto y se liberará en abierto junto con los demás recursos
propios al cierre del proyecto.

## 8. Mantenimiento

- **Responsable:** Mauricio Linares (datasets).
- **Para cambiar B1:** editar `base_cvs.json` o las listas de `cvs.py`, correr los dos
  comandos de arriba y actualizar las cifras de la sección 5.
- **Pendientes:**
  - verificar los tiers medio y bajo;
  - doble codificación de B3;
  - revisión nativa de B4;
  - URIs de ESCO para A2;
  - correr las 45 sesiones de B2.

## 9. Ética y protección de datos

- **Todo es sintético.** Ningún registro corresponde a una persona real. Los nombres y
  apellidos se combinan al azar, y DNI, teléfonos y correos son inventados. Cualquier
  coincidencia con una persona real es accidental y no identifica a nadie, porque no hay
  otros atributos reales asociados.
- No se recolectaron datos personales, así que la Ley N.º 29733 (Protección de Datos
  Personales) y su reglamento no se activan para estos datasets. Sí aplican a C1, las
  sesiones reales, que se anonimizarán conforme a esa ley.
- Las empresas de las vacantes y de las experiencias laborales son ficticias.
- El registro andino se escribió evitando la caricatura (ver B4) y requiere revisión nativa.
