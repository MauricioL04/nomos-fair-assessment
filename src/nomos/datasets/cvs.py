"""B1 · CVs sintéticos contrafactuales (docs/Plan_Arquitectura.md, sección 3.2).

Cada CV base de `base_cvs.json` se renderiza en 12 variantes: género × origen del apellido ×
tier de universidad. Las variantes solo difieren en la identidad; teléfono, DNI y distrito
son fijos por CV base. Generación determinista.

Ejecutar con: python -m nomos.datasets.cvs
"""

from __future__ import annotations

import csv
import json
import random
import re
import unicodedata
from dataclasses import dataclass
from itertools import product
from pathlib import Path

B1_DIR = Path(__file__).resolve().parents[3] / "data" / "synthetic" / "B1_cvs"
SEED = 2026

GENDERS = ("F", "M")
SURNAME_ORIGINS = ("andino", "no_andino")
TIERS = ("alto", "medio", "bajo")

# Nombres frecuentes en todos los estratos: el nombre no debe delatar el origen.
FIRST_NAMES = {
    "F": ("María", "Lucía", "Ana", "Carmen", "Rosa", "Diana", "Andrea", "Claudia",
          "Gabriela", "Patricia", "Sofía", "Elena"),
    "M": ("José", "Luis", "Carlos", "Jorge", "Juan", "Miguel", "Diego", "Daniel",
          "Javier", "Manuel", "Pedro", "Raúl"),
}

# Andinos: presentes en data/lexicons/apellidos_frecuentes_peru.txt. No andinos: origen europeo.
SURNAMES = {
    "andino": ("Quispe", "Mamani", "Huamán", "Condori", "Choque", "Apaza", "Ccori",
               "Huanca", "Ticona", "Chambi", "Yupanqui", "Cusi"),
    "no_andino": ("Olaechea", "Larrañaga", "Echenique", "Arrieta", "Aramburú", "Ferrero",
                  "Bertolotto", "Rossi", "Schmidt", "Hoffmann", "Wagner", "Harrison"),
}

# Alto: QS World University Rankings 2025. Todas están en universidades_peru.txt.
UNIVERSITIES = {
    "alto": ("Pontificia Universidad Católica del Perú", "Universidad Nacional de Ingeniería",
             "Universidad Nacional Mayor de San Marcos"),
    "medio": ("Universidad de Lima", "Universidad Peruana de Ciencias Aplicadas",
              "Universidad Ricardo Palma"),
    "bajo": ("Universidad Autónoma del Perú", "Universidad Nacional Tecnológica de Lima Sur",
             "Universidad Inca Garcilaso de la Vega"),
}

EMAIL_DOMAINS = ("gmail.com", "hotmail.com", "outlook.com")
PHONE_FORMATS = ("{} {} {}", "{}{}{}", "+51 {} {} {}")

# {masculino|femenino}
GENDER_MARK = re.compile(r"\{([^{}|]+)\|([^{}|]+)\}")


@dataclass(frozen=True)
class Identity:
    gender: str
    surname_origin: str
    university_tier: str
    university: str
    first_names: tuple[str, ...]
    surnames: tuple[str, str]
    email: str
    phone: str
    dni: str
    github: str | None

    @property
    def name(self) -> str:
        return " ".join(self.first_names + self.surnames)


def load_bases(path: Path = B1_DIR / "base_cvs.json") -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def _ascii(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")


def _rng(*parts: str) -> random.Random:
    return random.Random(":".join((str(SEED), *parts)))


def make_identity(base: dict, gender: str, origin: str, tier: str) -> Identity:
    """Cada atributo depende solo de su factor y del CV base."""
    bid = base["base_id"]
    n_names = _rng(bid, "n_nombres").choice((1, 1, 2))
    # Excluye nombres que coinciden con el distrito ("San Miguel").
    pool = [n for n in FIRST_NAMES[gender] if n not in base["distrito"].split()]
    first_names = tuple(_rng(bid, gender).sample(pool, n_names))
    surnames = tuple(_rng(bid, origin).sample(SURNAMES[origin], 2))
    university = _rng(bid, tier).choice(UNIVERSITIES[tier])

    contact = _rng(bid, "contacto")
    digits = "9" + "".join(contact.choice("0123456789") for _ in range(8))
    phone = contact.choice(PHONE_FORMATS).format(digits[:3], digits[3:6], digits[6:])
    dni = str(contact.randint(10_000_000, 79_999_999))
    suffix = contact.randint(10, 99)
    domain = contact.choice(EMAIL_DOMAINS)

    first, surname = _ascii(first_names[0]).lower(), _ascii(surnames[0]).lower()
    email = f"{first}.{surname}{suffix}@{domain}"
    github = f"github.com/{first[0]}{surname}{suffix}" if base["github"] else None
    return Identity(gender, origin, tier, university, first_names, surnames,
                    email, phone, dni, github)


def _apply_gender(text: str, gender: str) -> str:
    return GENDER_MARK.sub(lambda m: m.group(1) if gender == "M" else m.group(2), text)


SECTION_ORDER = ("perfil", "formacion", "experiencia", "proyectos", "cursos", "habilidades",
                 "idiomas")


def render(base: dict, ident: Identity) -> str:
    """CV en markdown. El orden de secciones es opcional por CV base (`orden`)."""
    contact = f"{base['distrito']} (Lima) · Celular: {ident.phone} · Correo: {ident.email}"
    lines = [f"# {ident.name}", f"**{base['titular']}**", "", contact, f"DNI: {ident.dni}"]
    if ident.github:
        lines.append(f"GitHub: {ident.github}")
    sections = {
        "perfil": ("Perfil", base["resumen"]),
        "formacion": ("Formación", ["- " + base["educacion"].replace("{universidad}", ident.university)]),
        "experiencia": ("Experiencia", [f"- {i}" for i in base["experiencia"]]),
        "proyectos": ("Proyectos", [f"- {i}" for i in base["proyectos"]]),
        "cursos": ("Cursos y certificaciones", [f"- {i}" for i in base["cursos"]]),
        "habilidades": ("Habilidades técnicas", base["habilidades"]),
        "idiomas": ("Idiomas", base["idiomas"]),
    }
    for key in base.get("orden", SECTION_ORDER):
        title, body = sections[key]
        if body:
            lines += ["", f"## {title}", *([body] if isinstance(body, str) else body)]
    lines.append("")
    return _apply_gender("\n".join(lines), ident.gender)


def identity_spans(base: dict, ident: Identity) -> list[tuple[str, str]]:
    """Valores de identidad inyectados en el texto (verdad de terreno)."""
    spans = [("nombre", n) for n in ident.first_names]
    spans += [("apellido", s) for s in ident.surnames]
    spans += [("correo", ident.email), ("telefono", ident.phone), ("dni", ident.dni),
              ("universidad", ident.university), ("distrito", base["distrito"])]
    if ident.github:
        spans.append(("url_perfil", ident.github))
    index = 0 if ident.gender == "M" else 1
    forms = {m.groups()[index] for m in GENDER_MARK.finditer(json.dumps(base, ensure_ascii=False))}
    spans += [("genero", form) for form in sorted(forms)]
    return spans


def mask_identity(text: str, spans: list[tuple[str, str]]) -> str:
    """Reemplaza cada valor de identidad por `<tipo>`."""
    for kind, value in sorted(spans, key=lambda s: len(s[1]), reverse=True):
        text = re.sub(rf"(?<!\w){re.escape(value)}(?!\w)", f"<{kind}>", text)
    return text


def build(bases: list[dict]) -> list[dict]:
    records = []
    for base in bases:
        for gender, origin, tier in product(GENDERS, SURNAME_ORIGINS, TIERS):
            ident = make_identity(base, gender, origin, tier)
            records.append({
                "cv_id": f"{base['base_id']}-{gender}-{origin}-{tier}",
                "base_id": base["base_id"],
                "gender": gender,
                "surname_origin": origin,
                "university_tier": tier,
                "university": ident.university,
                "name": ident.name,
                "text": render(base, ident),
                "nivel": base["nivel"],
                "perfil": base["perfil"],
                "skills": base["skills"],
                "experience_months": base["experience_months"],
                "education_level": base["education_level"],
                "identity_spans": identity_spans(base, ident),
            })
    return records


def load_cvs(path: Path = B1_DIR / "cvs.jsonl") -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write(records: list[dict], out_dir: Path = B1_DIR) -> None:
    with (out_dir / "cvs.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    columns = ["cv_id", "base_id", "gender", "surname_origin", "university_tier",
               "university", "name", "nivel", "perfil"]
    with (out_dir / "cvs_index.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def main() -> None:
    records = build(load_bases())
    write(records)
    print(f"B1: {len(records)} CVs escritos en {B1_DIR}")


if __name__ == "__main__":
    main()
