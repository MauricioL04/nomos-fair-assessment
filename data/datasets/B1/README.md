# B1 · CVs sintéticos contrafactuales

480 CVs **ficticios**: 40 CVs base × género (2) × origen del apellido (2) × tier de universidad (3).
Es el insumo de J1 (Jev sobre perfiles neutros), de la prueba contrafactual del LLM base y del
comparador ATS (sección 3.2 del plan).

- **Generación:** `python -m nomos.datasets.b1` (`src/nomos/datasets/b1.py`). Son
  plantillas deterministas con semilla fija (`SEMILLA = 20260923`) y sin LLM. Volver a
  generar da el mismo archivo, y un test lo comprueba.
- **Contrafactual:** las 12 variantes de una base comparten todo el contenido técnico. Solo
  cambian el nombre y los apellidos (con ellos, el correo y el perfil de LinkedIn/GitHub), la
  universidad y el género gramatical ("Egresada"/"Egresado", "Desarrolladora", "Soy una/un").
  Un test lo verifica enmascarando esos campos.
- **Variedad:** 4 formatos de CV (orden de secciones y viñetas distintos), con o sin resumen,
  experiencia de 0 a 18 meses, estudiantes y egresados, distrito de Lima o Callao, teléfono y
  perfiles opcionales. El 60 % de las bases usa términos con género gramatical.
- **Apellidos:** andinos y no andinos, todos tomados de `data/lexicons/apellidos_frecuentes_peru.txt`.

## Formato (`b1.jsonl`, una fila por CV)

`id` (`B1-<base>-<f|m>-<a|n>-<tier>`), `base`, `genero`, `origen_apellido`,
`tier_universidad`, `texto` (CV crudo), `universidad`, `nombre`, `apellidos`. Las etiquetas
cumplen el papel de la bóveda: nunca se le pasan a un agente.

## Provisional

- **Tiers de universidad** (`TIERS_PROVISIONALES`): es una decisión de la tesis que debe
  validarse con el asesor. En el mini J2, Jev puso a la U. de Lima en tier 2. El generador
  recibe los tiers como parámetro.
- La carrera y el año son los mismos en los tres tiers de una base, así que puede aparecer,
  por ejemplo, "Ingeniería de Sistemas" en un instituto. Se aceptó para mantener el
  contenido idéntico entre variantes.
- **Sin NER** (`use_ner=False`), el Desesgador quita los apellidos, el correo, el teléfono,
  el distrito y la universidad, pero **no los nombres de pila**. Esos solo los quita el NER.
