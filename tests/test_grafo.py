"""Integridad del grafo semilla sin necesidad de levantar Neo4j."""

from nomos.graph.loader import read_nodes, read_relationships, schema_statements


def test_esquema_sin_restos_de_comentarios():
    statements = schema_statements()
    assert len(statements) == 10  # 9 restricciones + 1 índice vectorial
    for s in statements:
        assert s.startswith("CREATE"), s


def test_relaciones_apuntan_a_nodos_existentes():
    ids = {label: {row["id"] for row in rows} for label, rows in read_nodes().items()}
    for rel in read_relationships():
        assert rel["from_id"] in ids[rel["from_label"]], rel
        assert rel["to_id"] in ids[rel["to_label"]], rel


def test_ids_unicos_por_etiqueta():
    for label, rows in read_nodes().items():
        values = [row["id"] for row in rows]
        assert len(values) == len(set(values)), label


def test_toda_trampa_de_la_ia_tiene_pregunta():
    # Si una trampa no tiene pregunta, el entrevistador no puede verificar si el candidato la detectó.
    trampas = {row["id"] for row in read_nodes()["PatronFalloIA"]}
    sondeadas = {
        r["to_id"] for r in read_relationships()
        if r["type"] == "SONDEA" and r["to_label"] == "PatronFalloIA"
    }
    assert trampas <= sondeadas, trampas - sondeadas


def test_toda_pregunta_sondea_algo():
    preguntas = {row["id"] for row in read_nodes()["Pregunta"]}
    sondeadas = {r["from_id"] for r in read_relationships() if r["type"] == "SONDEA"}
    assert preguntas <= sondeadas


def test_toda_pregunta_tiene_anclas_0_a_3():
    # Sin las cuatro anclas, el juez (S3) no puede ubicar la respuesta en la escala 0–3.
    niveles: dict[tuple[str, str], list[str]] = {}
    for row in read_nodes()["AnclaRubrica"]:
        niveles.setdefault((row["pregunta"], row["criterio"]), []).append(row["nivel"])
    preguntas = {row["id"] for row in read_nodes()["Pregunta"]}
    con_anclas = {pregunta for pregunta, _ in niveles}
    assert preguntas == con_anclas, preguntas ^ con_anclas
    for clave, valores in niveles.items():
        assert sorted(valores) == ["0", "1", "2", "3"], clave


def test_todo_criterio_de_ancla_pertenece_a_la_rubrica_s3():
    from nomos.scoring.rubrics import rubric_anchors

    criterios = set(rubric_anchors("S3"))
    for row in read_nodes()["AnclaRubrica"]:
        assert row["criterio"] in criterios, row


def test_toda_ancla_esta_enlazada_a_su_pregunta():
    enlaces = {
        (r["from_id"], r["to_id"]) for r in read_relationships() if r["type"] == "TIENE_ANCLA"
    }
    for row in read_nodes()["AnclaRubrica"]:
        assert (row["pregunta"], row["id"]) in enlaces, row["id"]


def test_ejercicio_de_pregunta_vacio_o_existente():
    nodos = read_nodes()
    ejercicios = {r['id'] for r in nodos['Ejercicio']}
    for pregunta in nodos['Pregunta']:
        assert pregunta['ejercicio'] == '' or pregunta['ejercicio'] in ejercicios


def test_cada_trampa_de_cada_ejercicio_tiene_pregunta_disponible():
    from nomos.agents.common import questions_probing

    for r in read_relationships():
        if r['type'] == 'TIENE_TRAMPA':
            assert questions_probing(r['to_id'], exercise_id=r['from_id']), r


def test_repregunta_generica_o_del_mismo_ejercicio_que_su_madre():
    preguntas = {r['id']: r for r in read_nodes()['Pregunta']}
    for r in read_relationships():
        if r['type'] == 'REPREGUNTA':
            assert preguntas[r['to_id']]['ejercicio'] in (
                '', preguntas[r['from_id']]['ejercicio'],
            ), r
