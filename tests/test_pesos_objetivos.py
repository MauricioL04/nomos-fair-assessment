import numpy as np
import pytest

from nomos.scoring.objective_weights import (
    bootstrap_reliability_weights,
    bootstrap_weights,
    critic_weights,
    entropy_weights,
    icc1,
    reliability_weights,
)
from nomos.scoring.weight_comparison import (
    compare_weightings,
    kendall_tau_b,
    spearman_rho,
    top_k_overlap,
    weighted_scores,
)


def _muestra(n: int = 60, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(0, 1, size=(n, 3))


def test_critic_suma_uno_y_es_no_negativo():
    w = critic_weights(_muestra())
    assert sum(w) == pytest.approx(1.0)
    assert min(w) >= 0


def test_critic_castiga_la_senal_redundante():
    # S1 y S2 son la misma señal; S3 es independiente y igual de dispersa.
    rng = np.random.default_rng(3)
    base = rng.uniform(0, 1, 200)
    m = np.column_stack([base, base, rng.uniform(0, 1, 200)])
    w1, w2, w3 = critic_weights(m)
    assert w1 == pytest.approx(w2)
    assert w3 > w1


def test_critic_senal_constante_pesa_cero():
    m = _muestra()
    m[:, 1] = 0.7
    w = critic_weights(m)
    assert w[1] == 0.0
    assert sum(w) == pytest.approx(1.0)


def test_critic_coincide_con_calculo_manual():
    m = np.array([[0.0, 0.0, 0.2], [0.5, 1.0, 0.9], [1.0, 0.6, 0.1], [0.3, 0.1, 0.5]])
    x = (m - m.min(0)) / (m.max(0) - m.min(0))
    sigma = x.std(0, ddof=1)
    r = np.corrcoef(x, rowvar=False)
    c = sigma * (1 - r).sum(1)
    assert critic_weights(m) == pytest.approx(tuple(c / c.sum()))


def test_critic_sin_variacion_falla():
    with pytest.raises(ValueError, match="discrimina"):
        critic_weights(np.full((10, 3), 0.5))


def test_rechaza_muestra_chica_o_con_faltantes():
    with pytest.raises(ValueError, match="al menos 3"):
        critic_weights([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    m = _muestra()
    m[0, 0] = np.nan
    with pytest.raises(ValueError, match="faltantes"):
        entropy_weights(m)


def test_entropia_da_mas_peso_a_la_senal_concentrada():
    concentrada = [0, 0, 0, 0, 1]  # entropía 0: separa a un candidato del resto
    repartida = [0, 0.25, 0.5, 0.75, 1]
    w = entropy_weights(np.column_stack([concentrada, repartida]))
    assert w[0] > w[1]
    assert sum(w) == pytest.approx(1.0)


def test_bootstrap_es_reproducible_y_ordena_el_intervalo():
    m = _muestra()
    a = bootstrap_weights(m, replicas=200, seed=7)
    b = bootstrap_weights(m, replicas=200, seed=7)
    assert a == b
    assert a.replicas == 200
    assert all(lo <= hi for lo, hi in zip(a.ci_low, a.ci_high, strict=True))
    assert a.weights == pytest.approx(critic_weights(m))


def test_kendall_casos_conocidos():
    assert kendall_tau_b(np.array([1, 2, 3, 4]), np.array([1, 2, 3, 4])) == pytest.approx(1.0)
    assert kendall_tau_b(np.array([1, 2, 3, 4]), np.array([4, 3, 2, 1])) == pytest.approx(-1.0)
    assert kendall_tau_b(np.array([1, 2, 3, 4]), np.array([1, 3, 2, 4])) == pytest.approx(4 / 6)
    # con empates (τ-b): 4 concordantes, n1 = n2 = 5
    assert kendall_tau_b(np.array([1, 2, 2, 3]), np.array([1, 2, 3, 3])) == pytest.approx(0.8)


def test_spearman_con_empates():
    rho = spearman_rho(np.array([1, 2, 2, 3]), np.array([1, 2, 3, 4]))
    assert rho == pytest.approx(4.5 / np.sqrt(22.5))


def test_top_k_solapamiento():
    a = np.array([0.9, 0.8, 0.1, 0.2])
    b = np.array([0.9, 0.1, 0.8, 0.2])
    assert top_k_overlap(a, b, 2) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        top_k_overlap(a, b, 0)


def test_pesos_iguales_dan_ranking_identico():
    m = _muestra()
    w = (1 / 3, 1 / 3, 1 / 3)
    r = compare_weightings(m, w, w)
    assert r["kendall_tau_b"] == pytest.approx(1.0)
    assert r["top_k_solapamiento"] == 1.0
    assert r["distancia_l1"] == 0.0


def test_comparacion_detecta_pesos_opuestos():
    m = _muestra(200)
    r = compare_weightings(m, (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    assert r["kendall_tau_b"] < 0.3
    assert r["diferencia_b_menos_a"]["S3"] == pytest.approx(1.0)


def test_weighted_scores_exige_pesos_validos():
    with pytest.raises(ValueError, match="sumar 1"):
        weighted_scores(_muestra(), (0.5, 0.5, 0.5))


def test_script_de_comparacion_lee_csv_y_marca_provisional(tmp_path):
    from experiments import comparar_pesos as cp

    csv_path = tmp_path / "senales.csv"
    filas = ["s1,s2,s3"] + [f"{a:.3f},{b:.3f},{c:.3f}" for a, b, c in _muestra(40)]
    csv_path.write_text("\n".join(filas), encoding="utf-8")
    matrix = cp.cargar_senales(csv_path)
    assert matrix.shape == (40, 2)  # P1.26: solo S1 y S3

    reporte = cp.comparar(matrix, (0.5, 0.5), "critic", replicas=50, k=None, seed=0)
    assert sum(reporte["pesos_objetivos"].values()) == pytest.approx(1.0)
    assert set(reporte["ic95_objetivos"]) == {"S1", "S3"}
    assert -1 <= reporte["comparacion"]["kendall_tau_b"] <= 1


def test_script_rechaza_senales_fuera_de_rango(tmp_path):
    from experiments import comparar_pesos as cp

    p = tmp_path / "s.json"
    p.write_text('[{"s1": 1.2, "s2": 0.5, "s3": 0.5}]', encoding="utf-8")
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        cp.cargar_senales(p)


def test_pesos_b2_simulado_incluye_sin_ia():
    from experiments.pesos_b2_simulado import correr

    r = correr(sesiones=3, replicas=20, poblacion=50)
    assert r["personas_excluidas"] == []
    for esquema in ("critic", "entropia", "fiabilidad_snr"):
        pesos = r["muestra_del_diseno"][esquema]["pesos"]
        assert set(pesos) == {"S1", "S3"}
        assert sum(pesos.values()) == pytest.approx(1.0)


def test_icc1_casos_manuales():
    # grupos [1,3] y [2,4]: MSB=1, MSW=2, k=2 → ICC = (1−2)/(1+2) = −1/3 (sin recorte)
    g = ["a", "a", "b", "b"]
    assert icc1([1, 3, 2, 4], g, clip=False) == pytest.approx(-1 / 3)
    assert icc1([1, 3, 2, 4], g) == 0.0
    # sin ruido dentro del sujeto: fiabilidad máxima (recortada a ICC_MAX)
    assert icc1([1, 1, 3, 3], g) == pytest.approx(0.999)


def test_icc1_admite_grupos_desiguales_y_rechaza_datos_insuficientes():
    assert 0 <= icc1([1, 1.1, 3, 3.2, 3.1, 5], ["a", "a", "b", "b", "b", "c"]) <= 0.999
    with pytest.raises(ValueError, match="al menos 2 sujetos"):
        icc1([1, 2, 3], ["a", "a", "a"])
    with pytest.raises(ValueError, match="más de una medición"):
        icc1([1, 2, 3], ["a", "b", "c"])


def _mediciones(ruido: tuple[float, float, float], sujetos: int = 30, k: int = 6, seed: int = 4):
    rng = np.random.default_rng(seed)
    verdadero = rng.normal(0, 1, size=(sujetos, 1))
    filas = verdadero[:, None, :] + rng.normal(0, 1, size=(sujetos, k, 3)) * np.array(ruido)
    g = np.repeat(np.arange(sujetos), k)
    return filas.reshape(-1, 3) + 5.0, g


def test_fiabilidad_da_menos_peso_a_la_senal_ruidosa():
    m, g = _mediciones(ruido=(0.3, 0.3, 3.0))
    w = reliability_weights(m, g)
    assert sum(w) == pytest.approx(1.0)
    assert w[2] < w[0] and w[2] < w[1]
    assert w[0] == pytest.approx(w[1], abs=0.15)


def test_fiabilidad_modo_icc_es_menos_extremo_que_snr():
    m, g = _mediciones(ruido=(0.3, 0.3, 3.0))
    assert reliability_weights(m, g, "icc")[2] > reliability_weights(m, g, "snr")[2]
    with pytest.raises(ValueError, match="mode"):
        reliability_weights(m, g, "otro")


def test_bootstrap_de_fiabilidad_es_reproducible():
    m, g = _mediciones(ruido=(0.3, 0.6, 1.5))
    a = bootstrap_reliability_weights(m, g, replicas=100, seed=2)
    b = bootstrap_reliability_weights(m, g, replicas=100, seed=2)
    assert a == b
    assert all(lo <= hi for lo, hi in zip(a.ci_low, a.ci_high, strict=True))


def test_pesos_relativos_sin_correlacion_son_los_r_cuadrado():
    from nomos.scoring.literature_weights import relative_weights

    rxy = np.array([0.4, 0.3, 0.2])
    assert relative_weights(np.eye(3), rxy) == pytest.approx(rxy**2)


def test_pesos_relativos_suman_el_r_cuadrado_y_son_positivos():
    from nomos.scoring.literature_weights import r_squared, relative_weights, standardized_betas

    rxx = np.array([[1, 0.5], [0.5, 1]])
    rxy = np.array([0.4, 0.2])
    # R² = (r1² − 2·r12·r1·r2 + r2²)/(1 − r12²) = 0.16
    assert r_squared(rxx, rxy) == pytest.approx(0.16)
    rw = relative_weights(rxx, rxy)
    assert rw.sum() == pytest.approx(0.16)
    assert (rw > 0).all()
    # el segundo predictor tiene β negativo en regresión; los pesos relativos no
    assert standardized_betas(rxx, rxy)[1] == pytest.approx(0.0, abs=1e-9)


def test_predictores_intercambiables_reciben_el_mismo_peso():
    from nomos.scoring.literature_weights import relative_weights

    rxx = np.array([[1, 0.3, 0.3], [0.3, 1, 0.3], [0.3, 0.3, 1]])
    rw = relative_weights(rxx, np.array([0.3, 0.3, 0.3]))
    assert rw == pytest.approx(np.full(3, rw.mean()))


def test_rechaza_matriz_incompatible():
    from nomos.scoring.literature_weights import relative_weights

    mala = np.array([[1, 0.9, -0.9], [0.9, 1, 0.9], [-0.9, 0.9, 1]])
    with pytest.raises(ValueError, match="definida positiva"):
        relative_weights(mala, np.array([0.3, 0.3, 0.3]))
    with pytest.raises(ValueError, match="simétrica"):
        relative_weights(np.array([[1, 0.2], [0.3, 1]]), np.array([0.3, 0.3]))


def test_monte_carlo_es_reproducible_y_suma_uno_al_renormalizar():
    from nomos.scoring.literature_weights import monte_carlo_weights

    nan = np.full((3, 3), np.nan)
    low, high = nan.copy(), nan.copy()
    low[0, 1] = low[0, 2] = low[1, 2] = 0.2
    high[0, 1] = high[0, 2] = high[1, 2] = 0.4
    args = (np.array([0.3, 0.3, 0.4]), np.array([0.1, 0.1, 0.1]), low, high)
    a = monte_carlo_weights(*args, draws=300, seed=1)
    b = monte_carlo_weights(*args, draws=300, seed=1)
    assert a == b
    assert a.draws_used + a.draws_rejected == 300
    assert all(lo <= m <= hi for lo, m, hi in zip(a.low, a.median, a.high, strict=True))
