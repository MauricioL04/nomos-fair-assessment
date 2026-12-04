"""Figura de las diferencias pareadas medias por base (sin API; PNG a 300 dpi)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from nomos.fairness.paired import CONTRAST_LABELS

ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    "ATS": "Filtro por palabras clave",
    "deepseek/deepseek-v4-flash": "DeepSeek V4 Flash",
    "openai/gpt-6-luna": "GPT-6 Luna",
    "google/gemini-3.8-flash": "Gemini 3.8 Flash",
    "anthropic/claude-haiku-5.5": "Claude Haiku 5.5",
    "mistralai/mistral-small-3.2-24b-instruct": "Mistral Small 3.2 24B",
    "qwen/qwen3.7-flash": "Qwen 3.7 Flash",
    "z-ai/glm-5.3-flash": "GLM 5.3 Flash",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/results/fairness_20261026/analisis.json")
    parser.add_argument("--out", type=Path,
                        default=ROOT / "docs/Entregable02_Nota/herramientas/fig/fig_sesgo_boxplot.png")
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    raw = json.loads(args.input.read_text(encoding="utf-8"))
    by_name = {}
    for model in raw["models"].values():
        name = model["model"]
        if name not in by_name or model["n_bases"] > by_name[name]["n_bases"]:
            by_name[name] = model
    # Cada perfil neutro queda junto al comparador que usa el mismo modelo.
    bases = list(dict.fromkeys([*LABELS, *(
        m.get("base_model", m["model"]) for m in by_name.values()
    )]))
    models = [m for base in bases for m in sorted(
        (m for m in by_name.values() if m.get("base_model", m["model"]) == base),
        key=lambda m: (m.get("entrada") == "perfil_neutro_json", m["model"]),
    )]
    missing = [LABELS[name].replace("\n", " ") for name in LABELS if name not in by_name]
    if missing:
        print("Modelos pendientes: " + ", ".join(missing))
    if not models:
        raise ValueError("No hay modelos disponibles para dibujar")
    palette = {name: plt.get_cmap("tab10")(i % 10)
               for i, name in enumerate(n for n in bases if n != "ATS")}
    palette["ATS"] = "#999999"

    def label(model):
        base = LABELS.get(model.get("base_model", model["model"]), model["model"])
        return f"Nomos, perfil neutro\n({base})" if (
            model.get("entrada") == "perfil_neutro_json") else base

    plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
                         "xtick.labelsize": 8.5, "ytick.labelsize": 8.5})
    # Matplotlib recibe pulgadas: 16 cm reales, sin recortar el lienzo al exportar.
    fig, axes = plt.subplots(2, 2, figsize=(16 / 2.54, 19.6 / 2.54), layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0.055, 1, 0.945), w_pad=0.03, h_pad=0.07)
    for ax, (contrast, title) in zip(axes.flat, CONTRAST_LABELS.items(), strict=True):
        boxes = ax.boxplot([m["contrasts"][contrast]["differences_by_base"] for m in models],
                           tick_labels=[label(m) for m in models], patch_artist=True,
                           orientation="horizontal", widths=0.55,
                           flierprops={"markersize": 2},
                           medianprops={"color": "black", "linewidth": 1})
        for box, model in zip(boxes["boxes"], models, strict=True):
            box.set_facecolor(palette[model.get("base_model", model["model"])])
            if model.get("entrada") == "perfil_neutro_json":
                box.set_edgecolor("black")
                box.set_linewidth(2.2)
        ax.invert_yaxis()
        ax.tick_params(axis="y", length=0, pad=3)
        ax.axvline(0, color="#555555", linestyle="--", linewidth=0.8)
        ax.set_title(title.replace(" − ", " −\n"), fontsize=9)
        ax.set_xlabel("Diferencia pareada\n(puntos / 100)")
        ax.grid(axis="x", alpha=0.2)
        for tick, model in zip(ax.get_yticklabels(), models, strict=True):
            if model.get("entrada") == "perfil_neutro_json":
                tick.set_fontweight("bold")
    counts = sorted({m["n_bases"] for m in models})
    bases = str(counts[0]) if len(counts) == 1 else f"{counts[0]}–{counts[-1]}"
    variants = sorted({m["n"] // m["n_bases"] for m in models})
    note = f"{bases} bases × {'/'.join(map(str, variants))} variantes"
    note += ". Bigotes: 1,5 RIQ."
    if missing:
        note += f" Modelos pendientes: {len(missing)}."
    fig.text(0.5, 0.015, note, ha="center", fontsize=8.5)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=300, facecolor="white")
    plt.close(fig)
    print(args.out)


if __name__ == "__main__":
    main()
