"""Choose the confidence and novelty thresholds from DEV data and record them (`make calibrate`).

Uses the DEV world only; the TEST world is never touched. Fits on one pair of seeds and checks the choice on a fresh
pair, then writes tests/golden/calibration.json. The three chosen numbers must then be copied into bayes.py and
rules.py by hand (tests/test_calibration.py fails if they disagree with the file).

    python tests/calibrate.py
"""
import json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from iso8583_agent import calibration as C  # noqa: E402
from iso8583_agent.bayes import expert_model  # noqa: E402
from iso8583_agent.simulator import generate_dataset, generate_novel_cases  # noqa: E402
from iso8583_agent.simulator_world import DEV_WORLD  # noqa: E402

SEEDS = {"calibration": 101, "novel": 202, "validation": 303, "novel_validation": 404}
N_KNOWN, N_NOVEL = 4000, 2000


def outcomes(cases, model):
    return C.evaluate([(c.label, c.traces, c.today) for c in cases], model)


def run():
    model = expert_model()
    known = outcomes(generate_dataset(DEV_WORLD, N_KNOWN, SEEDS["calibration"]), model)
    novel = outcomes(generate_novel_cases(DEV_WORLD, N_NOVEL, SEEDS["novel"]), model)
    post = C.choose_confident_posterior(known)
    score = C.choose_rule_confident_score(known)
    eps = C.choose_explained_min(known, novel)
    vknown = outcomes(generate_dataset(DEV_WORLD, N_KNOWN, SEEDS["validation"]), model)
    vnovel = outcomes(generate_novel_cases(DEV_WORLD, N_NOVEL, SEEDS["novel_validation"]), model)

    def above(os, key, bar):
        sel = [o for o in os if round(key(o), 9) >= bar]
        return len(sel), sum(c for c in (getattr(o, "top_correct") if key.__name__ == "p" else o.rule_correct for o in sel)) / max(1, len(sel))

    def p(o): return o.top_prob
    def s(o): return o.rule_score
    vfalse, vfound = C.novelty_rates(vknown, vnovel, eps)
    result = {
        "policy": {"target_precision": C.TARGET_PRECISION, "max_false_novelty": C.MAX_FALSE_NOVELTY,
                   "min_detection": C.MIN_DETECTION, "window": C.MIN_SUPPORT},
        "seeds": SEEDS, "n_known": N_KNOWN, "n_novel": N_NOVEL, "world": DEV_WORLD.name,
        "chosen": {"CONFIDENT_POSTERIOR": post, "CONFIDENT_SCORE": score, "EXPLAINED_MIN": eps},
        "fit": {"top1_accuracy": round(C.accuracy(known), 4),
                "novelty": dict(zip(("false", "detected"), map(lambda x: round(x, 4), C.novelty_rates(known, novel, eps))))},
        "validation": {"top1_accuracy": round(C.accuracy(vknown), 4),
                       "posterior_above_bar": dict(zip(("cases", "precision"), map(lambda x: round(x, 4), above(vknown, p, post)))),
                       "rule_score_above_bar": dict(zip(("cases", "precision"), map(lambda x: round(x, 4), above(vknown, s, score)))),
                       "novelty": {"false": round(vfalse, 4), "detected": round(vfound, 4)}},
        "reliability_posterior": [[a, n, round(m, 3)] for a, n, m in C.reliability_table([(o.top_prob, o.top_correct) for o in known])],
    }
    return result


if __name__ == "__main__":
    result = run()
    path = ROOT / "tests" / "golden" / "calibration.json"
    path.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    print(json.dumps(result, indent=1, sort_keys=True))
    print(f"wrote {path}")
