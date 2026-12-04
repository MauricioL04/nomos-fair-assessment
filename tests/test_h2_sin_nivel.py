"""H2 sin nivel educativo: el costo medido solo suma llamadas pagadas del screener."""

import json

from experiments import h2_sin_nivel as h2sn


def test_costo_medido_ignora_cache_y_otros_roles(tmp_path):
    m = h2sn.LLM[0]
    filas = [{"role": "baseline_screener", "model": m, "cached": False, "cost": 0.01},
             {"role": "baseline_screener", "model": m, "cached": True, "cost": 0.5},
             {"role": "judge", "model": m, "cached": False, "cost": 9.0},
             {"role": "baseline_screener", "model": "otro/llm", "cached": False, "cost": 9.0}]
    log = tmp_path / "log.jsonl"
    log.write_text("\n".join(json.dumps(f) for f in filas), encoding="utf-8")
    c = h2sn.costo_medido(log)
    assert c["por_modelo"][m] == {"llamadas": 2, "pagadas": 1, "usd": 0.01}
    assert c["usd_total"] == 0.01
