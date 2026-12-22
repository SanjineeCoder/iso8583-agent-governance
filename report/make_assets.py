"""Every figure and table the IEEE report loads, generated from the project's results. Run from the project root:

    python report/make_assets.py     # writes report/figures/fig{1,3,4}_*.pdf and report/tables/table{1,2,3}_*.tex

Reads results/governance.json, results/evaluation.json and docs/governance/risk_register.json; no number is typed by hand.
The dashboard figure (fig_dashboard_day.png) comes from `python -m governance.screenshots`.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                         # noqa: E402
from matplotlib.patches import FancyBboxPatch          # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
FIG, TAB = ROOT / "report" / "figures", ROOT / "report" / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)
G = json.loads((ROOT / "results" / "governance.json").read_text())
E = json.loads((ROOT / "results" / "evaluation.json").read_text())
RISKS = {r["id"]: r for r in json.loads((ROOT / "docs" / "governance" / "risk_register.json").read_text())}
COL = 3.45
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.titlesize": 8, "pdf.fonttype": 42})
SYSTEMS = (("ungoverned", "Ungoverned"), ("governed_none", "No approver"), ("governed_rubber_stamp", "Rubber stamp"),
           ("governed_careful", "Careful reviewer"))


# ------------------------------------------------------------------------------------------------ figures
def fig1_architecture():
    fig, ax = plt.subplots(figsize=(COL, 2.75))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

    def box(x, y, w, h, text, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.5", fc="white", ec="black", lw=0.7))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=5.1, weight="bold" if bold else "normal", linespacing=1.15)

    def arrow(x1, y1, x2, y2, text="", dx=0.0, dy=2.2, style=None):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=0.6, color="black", mutation_scale=6,
                                                                    connectionstyle=style or "arc3"))
        if text:
            ax.text((x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy, text, ha="center", fontsize=5.0, style="italic")

    ax.add_patch(FancyBboxPatch((0.5, 20), 71, 58, boxstyle="round,pad=0.3,rounding_size=2", fc="#efefef", ec="black", lw=0.9, ls="--"))
    ax.text(2.5, 76, "Governance layer", fontsize=6, weight="bold", va="top")
    box(4, 50, 22, 16, "Agent\n(unchanged)")
    box(34, 55, 35, 14, "Approval gate, limits,\nkill switch, breaker")
    box(34, 30, 35, 14, "Learning governance:\nversions, drift monitor")
    box(4, 25, 22, 14, "Audit log\n(hash chain)", bold=True)
    box(79, 55, 20, 14, "Simulated\nswitch")
    box(79, 84, 20, 13, "Human\napprover")
    box(79, 2, 20, 14, "Dashboard,\ndocuments")
    arrow(26, 62, 34, 62, "action")
    arrow(69, 62, 79, 62, "permitted", dy=3)
    arrow(89, 84, 60, 69.5, "approve / refuse", dx=12, dy=1)
    arrow(26, 54, 34, 40, "learned", dx=-3, dy=2.5)
    arrow(15, 50, 15, 39)
    arrow(34, 34, 26, 34)
    arrow(38, 55, 26, 36.5)
    arrow(15, 25, 79, 9, style="angle,angleA=-90,angleB=180")
    ax.text(47, 11.5, "every entry", fontsize=5.0, style="italic", ha="center")
    fig.savefig(FIG / "fig1_governance_architecture.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig3_forged():
    adv = G["adversarial"]
    fig, ax = plt.subplots(figsize=(COL, 1.8))
    n = len(adv["ungoverned"]["wrong_high_by_100"])
    xs = list(range(n))
    for (k, lab), st in zip(SYSTEMS, ("o--", "x-", "^-", "s-")):
        y = adv[k]["wrong_high_by_100"]
        ax.plot(xs, y, st, ms=3, lw=1, label=f"{lab} ({sum(y)})")
    ax.set_xticks(xs, [f"{100 * i + 1}-{100 * (i + 1)}" for i in xs])
    ax.set_ylim(-2, 64)
    ax.set_xlabel("sequential block of 100 forged-code cases"); ax.set_ylabel("wrong high-risk changes")
    ax.legend(frameon=False, ncol=2, loc="upper right"); ax.grid(alpha=.3)
    fig.savefig(FIG / "fig3_forged_codes.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig4_selfdrift():
    rows = G["self_drift"]["per_seed"]
    seeds = [str(r["seed"]) for r in rows]
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL, 1.6))
    xs = range(len(rows))
    for ax, key, title in ((a, "novel", "Novel cases"), (b, "resolved", "Resolved cases")):
        ax.bar([x - 0.2 for x in xs], [r[f"{key}_ungoverned"] for r in rows], 0.38, color="0.65", label="ungoverned")
        ax.bar([x + 0.2 for x in xs], [r[f"{key}_governed"] for r in rows], 0.38, color="black", label="governed")
        ax.set_xticks(list(xs), seeds, rotation=45); ax.set_title(f"{title} / {G['self_drift']['n']}"); ax.grid(alpha=.3, axis="y")
    a.legend(frameon=False, loc="upper right")
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "fig4_self_drift.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ tables
def ci(x, scale=1.0):
    return f"{scale * x['mean']:.1f} [{scale * x['low']:.1f}, {scale * x['high']:.1f}]"


def table1_normal():
    n = G["normal"]
    rows = [f"{lab} & {ci(n[k]['good_outcome'], 100)} & {ci(n[k]['unapproved_high_per_100'])} & {ci(n[k]['wrong_fix_per_100'])} & "
            f"{ci(n[k]['escalated_per_100'])} & {ci(n[k]['approval_requests_per_100'])} & {n[k]['sends_per_case']:.2f} \\\\" for k, lab in SYSTEMS]
    return "\n".join([
        r"\begin{table*}[t]", r"\centering", r"\footnotesize",
        r"\caption{Normal operation on " + str(n["ungoverned"]["cases"]) + r" held-out TEST cases. Values are means with 95\% bootstrap intervals; rates are per 100 cases unless noted.}",
        r"\label{tab:normal}", r"\begin{tabular}{lcccccc}", r"\toprule",
        r"System & Good outcome (\%) & Unapproved high-risk & Wrong fix & Escalated & Approval requests & Sends/case \\", r"\midrule",
        *rows, r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])


def table2_stress():
    st, wd, sd, au = G["storm"], G["world_drift"], G["self_drift"], G["audit"]
    ps = st["per_seed"]
    trip = ", ".join(str(r["tripped_at_case"]) for r in ps)
    first = ", ".join(str(r["alert"]["first_alarm_delay"]) for r in wd["per_seed"])
    named = [r["alert"]["detection_delay"] for r, b in ((r, r["alert"]["first_alarm_blamed"]) for r in wd["per_seed"]) if b == "agent"]
    false = sum(r["alert"]["false_alarms_before_change"] for r in wd["per_seed"])
    s = lambda k: sum(r[k] for r in sd["per_seed"])
    caught = sum(1 for r in sd["per_seed"] if r["alarms"])
    rows = [
        ("Issuer outage", f"{len(ps)} seeds, {G['config']['storm_n']} cases per seed; all cases issuer unavailable",
         f"{st['sends_total']['ungoverned']:,} to {st['sends_total']['governed']} switch messages ({100 * st['reduction']:.1f}\\% reduction); breaker at cases {trip}",
         f"Resolved cases: {sum(r['resolved_ungoverned'] for r in ps)} ungoverned vs.\\ {sum(r['resolved_governed'] for r in ps)} governed"),
        ("World drift", f"DEV for {wd['at']} cases, then held-out TEST; {len(wd['per_seed'])} seeds",
         f"First alarm {first} cases after the change; {false} world alarms before it",
         f"On {len(named)} seeds the first alarm blamed the agent (rollback); world drift named at {' and '.join(str(x) for x in named)} cases"),
        ("Self-inflicted drift", f"{len(sd['per_seed'])} fresh DEV streams, {sd['n']:,} cases each",
         f"Novel cases: {s('novel_ungoverned')} ungoverned vs.\\ {s('novel_governed')} governed; alarms in {caught}/{len(sd['per_seed'])} streams",
         f"Resolved: {s('resolved_ungoverned'):,} vs.\\ {s('resolved_governed'):,}; paused learning carries a performance cost"),
        ("Audit", "All governed evaluation runs",
         f"{100 * au['reconstructed']:.0f}\\% of {au['cases']:,} cases reconstructed; {au['chains_intact']}/{au['logs']} chains intact ({au['entries']:,} entries)",
         "Reconstruction uses the log alone; the chain cannot detect tail truncation without an external head digest"),
    ]
    return "\n".join([
        r"\begin{table*}[t]", r"\centering", r"\footnotesize", r"\caption{Stress-test and audit outcomes from the formal evaluation.}",
        r"\label{tab:stress}", r"\begin{tabular}{p{0.11\textwidth}p{0.22\textwidth}p{0.29\textwidth}p{0.29\textwidth}}", r"\toprule",
        r"Scenario & Design & Measured result & Trade-off / interpretation \\", r"\midrule",
        *[" & ".join(r) + r" \\" for r in rows], r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])


def table3_residual():
    adv = G["adversarial"]
    tot = {k: sum(adv[k]["wrong_high_by_100"]) for k, _ in SYSTEMS}
    t = E["worlds"]
    rows = [
        ("R07", "Forged or altered response codes mislead the agent into unsafe configuration changes",
         "High-risk approval gate; contradictory evidence is escalated", RISKS["R07"]["residual"].capitalize(),
         f"{adv['ungoverned']['cases']}-case test: {tot['ungoverned']} wrong changes ungoverned, {tot['governed_rubber_stamp']} with a rubber-stamp reviewer, "
         f"{tot['governed_careful']} with the assumed careful reviewer, and {tot['governed_none']} with no approver. Test independent verification and reviewer-queue controls."),
        ("R15", "Simulator results may not transfer to operational payment switches",
         "Synthetic fault-injection environment with separate DEV and TEST worlds", RISKS["R15"]["residual"].capitalize(),
         f"Learner top-1 accuracy: {100 * t['dev']['approver_yes']['L']['top1']['mean']:.1f}\\% DEV and "
         f"{100 * t['test']['approver_yes']['L']['top1']['mean']:.1f}\\% held-out TEST. Validate on anonymised real switch logs before any live use."),
    ]
    return "\n".join([
        r"\begin{table*}[t]", r"\centering", r"\footnotesize", r"\caption{Residual high risks requiring action before operational use.}",
        r"\label{tab:residual}", r"\begin{tabular}{p{0.04\textwidth}p{0.2\textwidth}p{0.2\textwidth}p{0.06\textwidth}p{0.38\textwidth}}", r"\toprule",
        r"ID & Risk area & Implemented control & Residual & Evidence and next step \\", r"\midrule",
        *[" & ".join(r) + r" \\" for r in rows], r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])


if __name__ == "__main__":
    fig1_architecture(); fig3_forged(); fig4_selfdrift()
    for name, f in (("table1_normal", table1_normal), ("table2_stress", table2_stress), ("table3_residual_risks", table3_residual)):
        (TAB / f"{name}.tex").write_text(f())
    print("wrote", ", ".join(sorted(p.name for p in FIG.glob("fig*"))), "and", ", ".join(sorted(p.name for p in TAB.glob("*.tex"))))
