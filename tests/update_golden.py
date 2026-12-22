"""Regenerate tests/golden/signatures.json and tests/golden/expert_model.json from the current code. Run ONLY after a deliberate change to a
signature or weight, then review the diff: the golden file exists so that no weight changes by accident.

    python tests/update_golden.py
"""
import json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from iso8583_agent.bayes import expert_model  # noqa: E402
from iso8583_agent.signatures import SIGNATURES  # noqa: E402


def pattern(p):
    return [p.name, p.side, p.field, p.value, p.source]


def serialise(signatures):
    return [{"id": s.id, "cls": s.cls.name, "weight": s.weight,
             "requires": [pattern(p) for p in s.requires], "forbids": [pattern(p) for p in s.forbids]}
            for s in signatures]


def serialise_model(model):
    """Every likelihood to 9 decimals (the expert beliefs, after normalisation) plus the class prior."""
    from iso8583_agent.features import FEATURES
    return {"prior": {c.name: round(p, 9) for c, p in model.prior().items()},
            "likelihood": {c.name: {f: {v: round(model.likelihood(c, f, v), 9) for v in FEATURES[f]} for f in FEATURES}
                           for c in model.counts}}


if __name__ == "__main__":
    path = ROOT / "tests" / "golden" / "signatures.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(serialise(SIGNATURES), indent=1) + "\n")
    print(f"wrote {len(SIGNATURES)} signatures to {path}")
    path = ROOT / "tests" / "golden" / "expert_model.json"
    path.write_text(json.dumps(serialise_model(expert_model()), indent=1, sort_keys=True) + "\n")
    print(f"wrote the expert model to {path}")
