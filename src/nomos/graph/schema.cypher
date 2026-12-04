// Esquema del grafo de conocimiento (docs/Plan_Arquitectura.md, sección 2.5).
// Capa de dominio: curada y validada por expertos.

CREATE CONSTRAINT concepto_id IF NOT EXISTS FOR (n:Concepto) REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT habilidad_esco_uri IF NOT EXISTS FOR (n:HabilidadESCO) REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT error_tipico_id IF NOT EXISTS FOR (n:ErrorTipico) REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT patron_fallo_ia_id IF NOT EXISTS FOR (n:PatronFalloIA) REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT ejercicio_id IF NOT EXISTS FOR (n:Ejercicio) REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT pregunta_id IF NOT EXISTS FOR (n:Pregunta) REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT ancla_rubrica_id IF NOT EXISTS FOR (n:AnclaRubrica) REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT vacante_id IF NOT EXISTS FOR (n:Vacante) REQUIRE n.id IS UNIQUE;

// Capa de sesión: una por candidato.
CREATE CONSTRAINT sesion_id IF NOT EXISTS FOR (n:Sesion) REQUIRE n.id IS UNIQUE;

// Re-ranking vectorial de preguntas. 1024 dimensiones = BGE-M3; ajustar si cambia el encoder.
CREATE VECTOR INDEX pregunta_embedding IF NOT EXISTS
FOR (p:Pregunta) ON (p.embedding)
OPTIONS {indexConfig: {`vector.dimensions`: 1024, `vector.similarity_function`: 'cosine'}};
