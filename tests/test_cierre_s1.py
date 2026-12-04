"""Carga opcional de corridas y familias estadísticas del cierre S1."""

import json

import pytest

from experiments import cierre_s1_analisis as cierre
from experiments import fig_sesgo_boxplot as figura
from nomos.datasets.b1 import generar_b1
from nomos.fairness import paired


def test_carga_incluye_modelos_nuevos_y_declara_faltantes(tmp_path, monkeypatch):
    monkeypatch.setattr(cierre, "ROOT", tmp_path)
    snapshot = {"models": {"ATS": {"scores": {"x": 0.5}}}}
    (tmp_path / "qwen_qwen3.7-flash.json").write_text(
        json.dumps({"scores": {"x": 0.8}, "fecha": "2026-10-26"}), encoding="utf-8")
    modelos, faltantes = cierre.load_models(snapshot, tmp_path)
    assert modelos["qwen/qwen3.7-flash"]["scores"] == {"x": 0.8}
    assert len(faltantes) == 6
    assert "qwen/qwen3.7-flash" not in faltantes


def test_puntajes_archivados_reproducen_carga_sin_runs(tmp_path, monkeypatch):
    archive = cierre.ROOT / cierre.ARCHIVE
    sources = {p.name: json.loads(p.read_text(encoding="utf-8")) for p in archive.glob("*.json")}
    assert len(sources) == 12
    monkeypatch.setattr(cierre, "ROOT", tmp_path)
    for filename, raw in sources.items():
        cierre.save(tmp_path / cierre.ARCHIVE / filename, raw)
    models, missing = cierre.load_models({"models": {}}, tmp_path / "sin_runs")
    assert missing == []
    assert len(models) == 11
    assert len(models["anthropic/claude-haiku-5.5"]["scores"]) == 1440
    assert len(models["qwen/qwen3.7-flash"]["scores"]) == 480


def test_holm_reserva_comparaciones_de_modelos_pendientes():
    modelos = {"a": {"contrasts": {"x": {"p": 0.001}, "y": {"p": 0.01}}}}
    paired.adjust_models(modelos, family_size=32)
    assert modelos["a"]["contrasts"]["x"]["p_holm"] == pytest.approx(0.032)
    assert modelos["a"]["contrasts"]["y"]["p_holm"] == pytest.approx(0.31)


def test_repeticiones_usa_media_de_tres_llamadas_y_no_pseudorreplica():
    rows = [r for r in generar_b1(n_bases=2)
            if (r.genero, r.origen_apellido, r.tier_universidad) in cierre.REPEATED_VARIANTS]
    notas = {r.id: [60, 70, 80] if r.genero == "masculino" else [50, 60, 70]
             for r in rows}
    r = paired.analyze_repeated(rows, notas, n_boot=100, n_perm=100)
    assert r["variantes_completas"] == 8
    assert r["rango_repeticion_media"] == 20
    c = r["comparaciones"]["genero:masculino-femenino"]
    assert c["n_bases"] == 2
    assert c["mean"] == 10
    assert c["ci95"] == [10, 10]
    assert c["p_holm"] == 1
    notas[rows[0].id][0] = None
    parcial = paired.analyze_repeated(rows, notas, n_boot=100, n_perm=100)
    assert parcial["variantes_completas"] == 7
    assert parcial["estado"] == "incompleto"
    assert parcial["comparaciones"] == {}


@pytest.mark.parametrize("cantidad", [1, 8])
def test_figura_tolera_faltantes_y_ocho_modelos(tmp_path, monkeypatch, cantidad):
    from matplotlib.figure import Figure
    from PIL import Image

    nombres = ["ATS", "deepseek/deepseek-v4-flash", "openai/gpt-6-luna",
               "google/gemini-3.8-flash", "anthropic/claude-haiku-5.5",
               "mistralai/mistral-small-3.2-24b-instruct", "qwen/qwen3.7-flash",
               "z-ai/glm-5.3-flash"][:cantidad]
    entrada, salida = tmp_path / "analisis.json", tmp_path / "fig.png"
    entrada.write_text(json.dumps({"models": {
        nombre: {"model": nombre, "dataset": "B1", "n_bases": 3, "n": 36, "contrasts": {
            contraste: {"differences_by_base": [-1, 0, 1]}
            for contraste in cierre.CONTRAST_LABELS}} for nombre in nombres}}), encoding="utf-8")
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "matplotlib"))
    monkeypatch.setattr("sys.argv", ["fig_sesgo_boxplot", "--input", str(entrada),
                                    "--out", str(salida)])
    savefig = Figure.savefig

    def guardar(fig, *args, **kwargs):
        assert fig._suptitle is None
        notas = [t.get_text() for t in fig.texts]
        assert len(notas) == 1
        assert "3 bases × 12 variantes" in notas[0]
        assert "\n" not in notas[0]
        assert ("pendientes" in notas[0]) == (cantidad < 8)
        assert fig.get_figwidth() * 2.54 == pytest.approx(16)
        assert fig.get_figheight() * 2.54 <= 20
        assert len(fig.axes) == 4
        assert {ax.get_subplotspec().get_gridspec().get_geometry() for ax in fig.axes} == {(2, 2)}
        for ax in fig.axes:
            assert len(ax.get_yticklabels()) == cantidad
            assert all(t.get_rotation() == 0 for t in ax.get_yticklabels())
            # Las cajas ocupan una categoría de y y los puntos de x.
            assert ax.get_xlabel() == "Diferencia pareada\n(puntos / 100)"
            assert ax.get_yticklabels()[0].get_text() == "Filtro por palabras clave"
        assert all(t.get_fontsize() >= 8.5 for ax in fig.axes
                   for t in [*ax.get_xticklabels(), *ax.get_yticklabels(), ax.yaxis.label])
        faces = {tuple(p.get_facecolor()) for p in fig.axes[0].patches}
        assert len(faces) == cantidad
        return savefig(fig, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", guardar)
    figura.main()
    with Image.open(salida) as img:
        assert img.size[0] == pytest.approx(16 / 2.54 * 300, abs=1)
        assert img.info["dpi"] == pytest.approx((300, 300), abs=0.1)


def test_figura_incluye_nomos_ampliado_con_borde_destacado(tmp_path, monkeypatch):
    from matplotlib.figure import Figure

    path = tmp_path / "a.json"
    path.write_text(json.dumps({"models": {
        name: {"model": name, "base_model": "google/gemini-3.8-flash",
               "entrada": entrada, "dataset": "B1+B1p+B1pp", "n_bases": 120, "n": 1440,
               "contrasts": {c: {"differences_by_base": [0, 1, 2]}
                             for c in cierre.CONTRAST_LABELS}}
        for name, entrada in (("google/gemini-3.8-flash", "cv_crudo"),
                              ("google/gemini-3.8-flash / Nomos (perfil neutro)",
                               "perfil_neutro_json"))}}), encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["fig", "--input", str(path), "--out", str(tmp_path / "f.png")])

    def revisar(fig, *a, **kw):
        assert "120 bases" in fig.texts[0].get_text()
        for ax in fig.axes:
            assert len(ax.patches) == 2
            assert ax.patches[1].get_linewidth() >= 2
            assert ax.patches[1].get_edgecolor() == (0, 0, 0, 1)
            labels = [t.get_text() for t in ax.get_yticklabels()]
            assert labels == ["Gemini 3.8 Flash", "Nomos, perfil neutro\n(Gemini 3.8 Flash)"]
            assert ax.patches[0].get_facecolor() == ax.patches[1].get_facecolor()
    monkeypatch.setattr(Figure, "savefig", revisar)
    figura.main()
