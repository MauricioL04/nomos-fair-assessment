"""Nombre público del paquete y compatibilidad de configuración del entorno."""

import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_paquete_y_metadatos_nomos():
    import nomos
    assert Path(nomos.__file__).resolve().parent == ROOT / "src/nomos"
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert config["project"]["name"] == "nomos"
    assert config["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == ["src/nomos"]
    assert "Nomos" in (ROOT / "web/index.html").read_text(encoding="utf-8")
    assert "NOMOS_DEMO=0" in (ROOT / ".env.example").read_text(encoding="utf-8")


@pytest.mark.parametrize("nueva,vieja,esperado", [
    (None, None, False), (None, "1", True), ("1", None, True), ("0", "1", False),
])
def test_demo_lee_nomos_y_alias_anterior_con_prioridad(monkeypatch, nueva, vieja, esperado):
    from nomos.config import Settings
    for nombre, valor in (("NOMOS_DEMO", nueva), ("EVALJR_DEMO", vieja)):
        monkeypatch.delenv(nombre, raising=False)
        if valor is not None:
            monkeypatch.setenv(nombre, valor)
    assert Settings(_env_file=None).nomos_demo is esperado
