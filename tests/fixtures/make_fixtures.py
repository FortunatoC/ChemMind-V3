#!/usr/bin/env python3
"""Generate the local test fixtures (BRAT / BioC / CoNLL / Matscholar JSON).

Character offsets are computed from the text itself, so the fixtures can never
drift out of sync with their annotations. Run once; the generated files are
committed and the tests read them statically.
"""

from __future__ import annotations

import json
from pathlib import Path

FIXTURES = Path(__file__).resolve().parent


def span(text: str, needle: str) -> tuple[int, int]:
    start = text.index(needle)
    return start, start + len(needle)


def write_brat() -> None:
    text = (
        "TiO2 nanoparticles were synthesized with Fe3O4 cores. "
        "The polymer polystyrene formed a shell. "
        "Ethanol was used as the solvent."
    )
    (FIXTURES / "brat").mkdir(exist_ok=True)
    (FIXTURES / "brat" / "sample.txt").write_text(text, encoding="utf-8")

    annotations = [
        ("TiO2", "INORGANIC"),
        ("Fe3O4", "INORGANIC"),
        ("polystyrene", "POLYMER"),
        # composite: second annotation on the same span -> POLYMER + CHEM_OR_MAT
        ("polystyrene", "CHEM_OR_MAT"),
        # solvent stopword: annotated at source, dropped during ingestion
        ("Ethanol", "ORGANIC"),
    ]
    lines = []
    for i, (needle, label) in enumerate(annotations, start=1):
        s, e = span(text, needle)
        lines.append(f"T{i}\t{label} {s} {e}\t{needle}")
    (FIXTURES / "brat" / "sample.ann").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_bioc() -> None:
    text = (
        "Poly(3-hexylthiophene) and TiO2 were blended. "
        "Chloroform carried the solution."
    )
    annotations = [("TiO2", "INORGANIC"), ("Chloroform", "ORGANIC")]
    ann_xml = []
    for i, (needle, label) in enumerate(annotations):
        s, e = span(text, needle)
        ann_xml.append(
            f'    <annotation type="{label}">\n'
            f"      <refId>p0</refId>\n"
            f"      <offset>{s}</offset>\n"
            f"      <len>{e - s}</len>\n"
            f"    </annotation>"
        )
    bioc = (
        '<?xml version="1.0" ?>\n'
        '<collection>\n'
        '  <passage>\n'
        '    <text>\n'
        "      <body>\n"
        f"        <plain>{text}</plain>\n"
        "      </body>\n"
        "    </text>\n"
        "    <annotations>\n"
        + "\n".join(ann_xml)
        + "\n    </annotations>\n"
        "  </passage>\n"
        "</collection>\n"
    )
    (FIXTURES / "bioc").mkdir(exist_ok=True)
    (FIXTURES / "bioc" / "sample.bioc").write_text(bioc, encoding="utf-8")


def write_conll() -> None:
    rows = [
        ("TiO2", "B-INORGANIC"),
        ("nanoparticles", "O"),
        ("were", "O"),
        ("blended", "O"),
        ("with", "O"),
        ("Fe3O4", "B-INORGANIC"),
        ("cores", "O"),
        (".", "O"),
    ]
    lines = [f"{tok}\t{tag}" for tok, tag in rows]
    (FIXTURES / "conll").mkdir(exist_ok=True)
    (FIXTURES / "conll" / "sample.conll").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_matscholar() -> None:
    text = "Polystyrene films were cast from toluene solution."
    s, e = span(text, "Polystyrene")
    payload = {
        "docs": [
            {
                "text": text,
                "entities": [{"start": s, "end": e, "type": "POLYMER"}],
            }
        ]
    }
    (FIXTURES / "matscholar").mkdir(exist_ok=True)
    (FIXTURES / "matscholar" / "sample.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )


def write_bioc_pubtator() -> None:
    """PubTator-derived BioC (BC5CDR flavour): direct <text> node, labels in
    <infon key="type">, offsets in <location offset= length=>."""
    text = "Naloxone reverses the antihypertensive effect of clonidine."
    annotations = [("Naloxone", "Chemical"), ("clonidine", "Chemical")]
    ann_xml = []
    for i, (needle, label) in enumerate(annotations):
        s, e = span(text, needle)
        ann_xml.append(
            f"    <annotation id='{i}'>\n"
            f'      <infon key="type">{label}</infon>\n'
            f"      <location offset='{s}' length='{e - s}' />\n"
            f"      <text>{needle}</text>\n"
            f"    </annotation>"
        )
    bioc = (
        "<?xml version='1.0' encoding='UTF-8'?>\n"
        "<collection>\n"
        "  <document>\n"
        "    <id>227508</id>\n"
        "    <passage>\n"
        '      <infon key="type">title</infon>\n'
        f"      <text>{text}</text>\n"
        + "\n".join(ann_xml)
        + "\n    </passage>\n"
        "  </document>\n"
        "</collection>\n"
    )
    (FIXTURES / "bioc").mkdir(exist_ok=True)
    (FIXTURES / "bioc" / "pubtator_sample.bioc").write_text(bioc, encoding="utf-8")


def write_jsonl_ner() -> None:
    """PolymerAbstracts flavour: JSONL of {"words": [...], "ner": [...]};
    consecutive same-label tokens form one span."""
    rows = [
        {
            "words": ["Low-density", "polyethylene", "nanofibers", "were", "made",
                      "with", "MWCNTs", "."],
            "ner": ["POLYMER", "POLYMER", "O", "O", "O", "O", "ORGANIC", "O"],
        },
        {
            "words": ["TiO2", "filled", "epoxy", "was", "cured", "."],
            "ner": ["INORGANIC", "O", "POLYMER", "O", "O", "O"],
        },
    ]
    (FIXTURES / "jsonl_ner").mkdir(exist_ok=True)
    (FIXTURES / "jsonl_ner" / "sample.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )


def main() -> None:
    write_brat()
    write_bioc()
    write_bioc_pubtator()
    write_conll()
    write_matscholar()
    write_jsonl_ner()
    print("fixtures written to", FIXTURES)


if __name__ == "__main__":
    main()