from nomos.baselines.ats import KeywordATS


def test_puntua_por_coincidencia_de_palabras_clave():
    ats = KeywordATS(keywords=("Python", "FastAPI", "Docker", "PostgreSQL"))
    assert ats.score("Sé python y fastapi") == 0.5


def test_no_entiende_sinonimos():
    # Esta es la debilidad que la tesis ataca: el ATS no reconoce "Postgres" como PostgreSQL.
    ats = KeywordATS(keywords=("PostgreSQL",), threshold=1.0)
    assert not ats.passes("Diseñé el esquema en Postgres")


def test_ignora_tildes_y_coincidencias_parciales():
    ats = KeywordATS(keywords=("API", "programación"))
    assert ats.score("Hice programacion de apis") == 0.5  # "apis" no es "API" para un ATS literal
