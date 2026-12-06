"""Rebuild every table, statistic and figure from the saved run logs (runs/logs).

    python analyze.py            # writes results/*.csv, results/summary.json, results/figs/*.pdf|png
"""
import ast
import json
import re
import math
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests

from hms.cases import CASES, TIERS

ROOT = Path(__file__).parent
LOGS, OUT = ROOT / "runs" / "logs", ROOT / "results"
FIG = OUT / "figs"
GOLD = {c["id"] for c in CASES}
MAIN = ["NA", "SA-A", "MAS-A"]
ABL = ["MAS-A", "MAS-A-noReviewer", "MAS-A-noMatching"]
LLMS = ["SA-A", "SA-B", "MAS-A", "MAS-B", "MAS-matchB"]
LABEL = {"NA": "Non-agentic (rules+CP-SAT)", "SA-A": "Single agent", "MAS-A": "Multi-agent",
         "MAS-A-noReviewer": "MAS - reviewer", "MAS-A-noMatching": "MAS - matching agent",
         "MAS-matchB": "MAS, matching on B", "SA-B": "Single agent (B)", "MAS-B": "Multi-agent (B)"}
COL = {"NA": "#8C8C8C", "SA-A": "#4C72B0", "MAS-A": "#DD8452"}


def load():
    rows, traces = [], {}
    for f in LOGS.glob("*/*/*.json"):
        d = json.loads(f.read_text(encoding="utf-8"))
        r = d["result"]
        if r["case"] not in GOLD:
            continue
        r = {k: v for k, v in r.items() if k not in ("by_role", "verdicts")}
        if r["condition"] != "NA":
            # model calls within a run are sequential: latency = sum of recorded call latencies
            # (identical across live runs and cache replays; tool time is < 10 ms)
            r["latency_s"] = r["llm_latency_s"]
        r["violations"] = "; ".join(r["violations"])
        rows.append(r)
        traces[(r["condition"], r["seed"], r["case"])] = d
    return pd.DataFrame(rows), traces


def pass_k(succ, k):
    n = succ.shape[1]
    s = succ.sum(1)
    at = np.mean([1 - comb(n - c, k) / comb(n, k) for c in s])
    hat = np.mean([comb(c, k) / comb(n, k) for c in s])
    return at, hat


def per_condition(df, cond):
    d = df[df.condition == cond]
    if d.empty:
        return None
    seeds = sorted(d.seed.unique())
    by_seed = d.groupby("seed")
    out = {"condition": cond, "n_runs": len(d), "n_cases": d.case.nunique(), "seeds": seeds}
    for m in ["success", "n_violations", "tool_calls", "tool_errors", "llm_calls", "replans", "rejections",
              "tokens", "cost_usd", "latency_s", "rate_limit_wait_s"]:
        vals = by_seed[m].mean()
        out[m] = {"mean": float(vals.mean()), "sd": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                  "per_seed": [float(vals.get(s, np.nan)) for s in seeds]}
    reg = d.regret.dropna()
    out["regret"] = {"mean": float(reg.mean()) if len(reg) else None,
                     "sd": float(d.groupby("seed").regret.mean().std(ddof=1)) if len(reg) else None}
    piv = d.pivot_table(index="case", columns="seed", values="success")
    if piv.shape[1] == 3 and not piv.isna().any().any():
        out["pass@3"], out["pass^3"] = pass_k(piv.values.astype(int), 3)
        out["pass@1"] = float(piv.values.mean())
    out["by_tier"] = {t: {"mean": float(d[d.tier == t].groupby("seed").success.mean().mean()),
                          "sd": float(d[d.tier == t].groupby("seed").success.mean().std(ddof=1))}
                      for t in TIERS if len(d[d.tier == t])}
    out["terminated"] = dict(Counter(d.terminated))
    out["errors"] = int(d.error.notna().sum())
    out["outcomes"] = dict(Counter(d.outcome))
    return out


def paired(df, a, b, metric, kind):
    """b minus a, paired by case after averaging seeds."""
    pa = df[df.condition == a].groupby("case")[metric].mean()
    pb = df[df.condition == b].groupby("case")[metric].mean()
    idx = pa.index.intersection(pb.index)
    if len(idx) < 3:
        return None
    pa, pb = pa[idx], pb[idx]
    d = (pb - pa).values
    rng = np.random.default_rng(0)
    boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    res = {"a": a, "b": b, "metric": metric, "delta": float(d.mean()), "ci": [float(lo), float(hi)], "n": len(d)}
    if kind == "binary":
        sa, sb = pa.values >= 0.5, pb.values >= 0.5
        n01 = int((~sa & sb).sum())   # b solves, a fails
        n10 = int((sa & ~sb).sum())
        res.update(test="McNemar (exact)", p=float(mcnemar([[0, n10], [n01, 0]], exact=True).pvalue) if n01 + n10 else 1.0,
                   effect=f"b-only {n01} / a-only {n10}",
                   odds_ratio=(n01 / n10) if n10 else (math.inf if n01 else 1.0))
    else:
        nz = d[d != 0]
        res.update(test="Wilcoxon", p=float(wilcoxon(pb.values, pa.values).pvalue) if len(nz) else 1.0)
        gt = sum((x > y) for x in pb.values for y in pa.values)
        lt = sum((x < y) for x in pb.values for y in pa.values)
        res["effect"] = f"Cliff's delta {(gt - lt) / (len(pa) * len(pb)):+.2f}"
    return res


# --------------------------------------------------------------------- error labels
CODEBOOK = {
    "Misread request": "booked/moved into a slot that breaks a stated constraint (specialty, doctor, day or time)",
    "Infeasible request accepted": "booked something although no valid answer existed (correct = decline)",
    "False decline / no action": "feasible request, but nothing was booked",
    "Missed re-plan": "an affected appointment was left in an invalid slot or lost",
    "Collateral change": "changed an unrelated appointment or made an unrequested booking",
    "Wrong tool arguments": "at least one tool call rejected (bad ids/arguments or invalid slot) in a failed run",
    "Run aborted": "step limit, token budget or provider error ended the run",
}


def labels_for(r):
    L = set()
    v = r["violations"] or ""
    if "request constraint violated" in v and r["tier"] != "dynamic":
        L.add("Misread request")
    if r["outcome"] == "booked_infeasible":
        L.add("Infeasible request accepted")
    if r["outcome"] in ("false_decline", "no_booking", "no_decline"):
        L.add("False decline / no action")
    if r["tier"] == "dynamic" and ("unavailable" in v or "lost" in v or "not cancelled" in v
                                   or "request constraint violated" in v):
        L.add("Missed re-plan")
    if "collateral" in v or "unrequested" in v or "wrong patient" in v or "duplicate" in v:
        L.add("Collateral change")
    if r["tool_errors"] > 0:
        L.add("Wrong tool arguments")
    if r["terminated"] not in ("normal", "review limit") or isinstance(r["error"], str):
        L.add("Run aborted")
    return L


PRIMARY_ORDER = ["Infeasible request accepted", "Misread request", "Missed re-plan", "Collateral change",
                 "False decline / no action", "Run aborted", "Wrong tool arguments"]


def primary_label(r):
    """One cause per failed run (instructor feedback): the most specific label wins."""
    L = labels_for(r)
    for k in PRIMARY_ORDER:
        if k in L:
            return k
    return "Run aborted"


def primary_table(df, conds):
    fails = df[(df.success == 0) & df.condition.isin(conds)]
    tab = {c: Counter() for c in conds}
    examples = {}
    for _, r in fails.sort_values(["condition", "case", "seed"]).iterrows():
        k = primary_label(r)
        tab[r["condition"]][k] += 1
        examples.setdefault(r["condition"], {}).setdefault(k, f"{r['case']} seed {r['seed']}: {r['violations'] or r['outcome']}")
    return {c: {k: tab[c].get(k, 0) for k in PRIMARY_ORDER} for c in conds}, examples


# --------------------------------------------------------------------- component-level evaluation
INTENT = {"book": {"book"}, "move": {"reschedule", "rebook_unavailable_doctor"}, "cancel": {"cancel"}}


def _hours(times):
    out = set()
    for t in times or []:
        try:
            out.add(int(str(t).split(":")[0]))
        except ValueError:
            pass
    return out


def _json_obj(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def component_eval(traces):
    """Score the understanding step (NA parser, MAS matching agent) against the hidden specification,
    and the checking step (MAS reviewer, SA self-check) against the checker's final verdict."""
    case_by_id = {c["id"]: c for c in CASES}
    spec = {}
    for (cond, seed, cid), d in traces.items():
        case = case_by_id[cid]
        g = case["goal"]
        first = None
        if cond == "NA":
            msgs = [t for t in d["trace"] if t["type"] == "message" and t["agent"] == "parser"]
            if msgs:
                try:
                    p = ast.literal_eval(msgs[0]["content"])
                    first = {"specialty": p.get("specialty"), "dates": set(p.get("dates") or []),
                             "hours": set(p.get("hours") or []), "intent": None}
                except (ValueError, SyntaxError):
                    first = None
        elif cond in ("MAS-A", "MAS-B", "MAS-matchB", "MAS-A-noReviewer"):
            msgs = [t for t in d["trace"] if t["type"] == "message" and t["agent"] == "matching"]
            p = _json_obj(msgs[0]["content"]) if msgs else None
            if p:
                first = {"specialty": p.get("specialty"), "dates": set(p.get("allowed_dates") or []),
                         "hours": _hours(p.get("allowed_start_times")), "intent": p.get("intent")}
        else:
            continue
        s = spec.setdefault(cond, Counter())
        s["runs"] += 1
        if first is None:
            s["no_spec"] += 1
            continue
        if g["type"] in INTENT and first["intent"] is not None:
            s["intent_n"] += 1
            s["intent_ok"] += first["intent"] in INTENT[g["type"]]
        if g["type"] == "book":
            h = g["hard"]
            s["book_n"] += 1
            sp = (first["specialty"] or "").lower().rstrip("s")
            ok_sp = sp == h["specialty"].lower().rstrip("s")
            ok_d = first["dates"] == set(h["dates"])
            ok_h = first["hours"] == set(h["hours"])
            s["spec_ok"] += ok_sp
            s["dates_ok"] += ok_d
            s["hours_ok"] += ok_h
            s["all_ok"] += ok_sp and ok_d and ok_h
    review = {}
    for (cond, seed, cid), d in traces.items():
        if cond not in ("SA-A", "SA-B", "MAS-A", "MAS-B", "MAS-matchB", "MAS-A-noMatching"):
            continue
        vs = d["result"].get("verdicts") or []
        if not vs:
            continue
        last = vs[-1]
        ok = bool(d["result"]["success"])
        r = review.setdefault(cond, Counter())
        r[("ok" if ok else "fail") + "_" + ("approve" if last == "approve" else "reject")] += 1
    out_r = {}
    for c, r in review.items():
        fails = r["fail_approve"] + r["fail_reject"]
        oks = r["ok_approve"] + r["ok_reject"]
        out_r[c] = dict(r, errors_caught=(r["fail_reject"] / fails) if fails else None,
                        false_alarms=(r["ok_reject"] / oks) if oks else None)
    out_s = {}
    for c, s in spec.items():
        out_s[c] = dict(s, **{f"{k}_rate": (s[k] / s["book_n"]) if s["book_n"] else None
                              for k in ("spec_ok", "dates_ok", "hours_ok", "all_ok")},
                        intent_rate=(s["intent_ok"] / s["intent_n"]) if s["intent_n"] else None)
    return {"understanding": out_s, "checking": out_r}


def run_level_mcnemar(df, a, b):
    """Sensitivity check: McNemar over all 72 (case, seed) pairs instead of per-case majority."""
    pa = df[df.condition == a].set_index(["case", "seed"]).success
    pb = df[df.condition == b].set_index(["case", "seed"]).success
    idx = pa.index.intersection(pb.index)
    sa, sb = pa[idx].values == 1, pb[idx].values == 1
    n01, n10 = int((~sa & sb).sum()), int((sa & ~sb).sum())
    p = float(mcnemar([[0, n10], [n01, 0]], exact=True).pvalue) if n01 + n10 else 1.0
    return {"a": a, "b": b, "n_pairs": len(idx), "b_only": n01, "a_only": n10, "p": p}


def error_table(df, conds):
    fails = df[(df.success == 0) & df.condition.isin(conds)]
    tab = {c: Counter() for c in conds}
    for _, r in fails.iterrows():
        for l in labels_for(r):
            tab[r["condition"]][l] += 1
    return {c: {k: tab[c].get(k, 0) for k in CODEBOOK} for c in conds}, \
        {c: int((df[df.condition == c].success == 0).sum()) for c in conds}


# --------------------------------------------------------------------- figures
def figs(df, summ):
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    # 1) success by tier
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    tiers = TIERS + ["all"]
    w = 0.26
    for i, c in enumerate([c for c in MAIN if c in summ]):
        means = [summ[c]["by_tier"].get(t, {}).get("mean", 0) for t in TIERS] + [summ[c]["success"]["mean"]]
        sds = [summ[c]["by_tier"].get(t, {}).get("sd", 0) for t in TIERS] + [summ[c]["success"]["sd"]]
        ax.bar(np.arange(len(tiers)) + (i - 1) * w, means, w, yerr=sds, capsize=2, color=COL[c], label=LABEL[c])
    ax.set_xticks(range(len(tiers)), [t.capitalize() for t in tiers], fontsize=6)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Success rate")
    ax.legend(fontsize=6.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=3)
    fig.tight_layout()
    fig.savefig(FIG / "success_by_tier.pdf")
    fig.savefig(FIG / "success_by_tier.png", dpi=200)
    plt.close(fig)
    # 2) cost vs success, one point per seed
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    for c, mk in [("SA-A", "o"), ("MAS-A", "s"), ("SA-B", "^"), ("MAS-B", "D"),
                  ("MAS-A-noReviewer", "v"), ("MAS-A-noMatching", "<"), ("MAS-matchB", ">")]:
        if c not in summ:
            continue
        d = df[df.condition == c].groupby("seed")[["tokens", "success"]].mean()
        ax.scatter(d.tokens / 1000, d.success, marker=mk, s=18, label=LABEL[c],
                   color=COL.get(c, None))
    if "NA" in summ:
        ax.axhline(summ["NA"]["success"]["mean"], ls="--", color="#8C8C8C", lw=0.8)
        ax.text(35, summ["NA"]["success"]["mean"] + 0.01, "non-agentic (0 tokens)", fontsize=6, color="#555", ha="right")
    ax.set_xlabel("Tokens per case (thousands)")
    ax.set_ylabel("Success rate")
    ax.legend(fontsize=5.5, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "cost_vs_success.pdf")
    fig.savefig(FIG / "cost_vs_success.png", dpi=200)
    plt.close(fig)
    # 3) trajectory: tool calls and LLM calls per case (box) for SA vs MAS
    fig, axs = plt.subplots(1, 2, figsize=(3.5, 2.2))
    for ax, m, t in [(axs[0], "tool_calls", "Tool calls / case"), (axs[1], "llm_calls", "LLM calls / case")]:
        data = [df[df.condition == c].groupby("case")[m].mean().values for c in ["SA-A", "MAS-A"] if c in summ]
        if data:
            bp = ax.boxplot(data, widths=0.5, patch_artist=True)
            for patch, c in zip(bp["boxes"], ["SA-A", "MAS-A"]):
                patch.set_facecolor(COL[c])
            ax.set_xticks([1, 2], ["SA", "MAS"])
        ax.set_title(t, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "trajectory.pdf")
    fig.savefig(FIG / "trajectory.png", dpi=200)
    plt.close(fig)


def main():
    df, traces = load()
    OUT.mkdir(exist_ok=True)
    df.sort_values(["condition", "seed", "case"]).to_csv(OUT / "all_runs.csv", index=False)
    summ = {c: s for c in df.condition.unique() if (s := per_condition(df, c))}
    tests = []
    for a, b in [("SA-A", "MAS-A"), ("NA", "MAS-A"), ("NA", "SA-A"), ("SA-B", "MAS-B"),
                 ("MAS-A", "MAS-A-noReviewer"), ("MAS-A", "MAS-A-noMatching"), ("MAS-A", "MAS-matchB")]:
        if a in summ and b in summ:
            tests.append(paired(df, a, b, "success", "binary"))
            for m in ["n_violations", "tokens", "latency_s", "tool_calls"]:
                if not (a == "NA" and m in ("tokens", "tool_calls")):
                    tests.append(paired(df, a, b, m, "numeric"))
    tests = [t for t in tests if t]
    # Holm within each comparison pair
    for pair in {(t["a"], t["b"]) for t in tests}:
        grp = [t for t in tests if (t["a"], t["b"]) == pair]
        adj = multipletests([t["p"] for t in grp], method="holm")[1]
        for t, p in zip(grp, adj):
            t["p_holm"] = float(p)
    conds = [c for c in ["NA", "SA-A", "MAS-A", "MAS-A-noReviewer", "MAS-A-noMatching", "SA-B", "MAS-B",
                         "MAS-matchB"] if c in summ]
    err, nfail = error_table(df, conds)
    prim, examples = primary_table(df, conds)
    comp = component_eval(traces)
    runlevel = [run_level_mcnemar(df, a, b) for a, b in [("SA-A", "MAS-A"), ("NA", "MAS-A"), ("NA", "SA-A"),
                                                        ("SA-B", "MAS-B"), ("MAS-A", "MAS-matchB")]
                if a in summ and b in summ]
    per_case = df.pivot_table(index="case", columns="condition", values="success", aggfunc="mean")
    per_case.to_csv(OUT / "success_per_case.csv")
    json.dump({"conditions": summ, "tests": tests, "run_level_mcnemar": runlevel, "errors": err,
               "errors_primary": prim, "error_examples": examples, "n_failed_runs": nfail,
               "component": comp, "codebook": CODEBOOK}, open(OUT / "summary.json", "w"), indent=1, default=str)
    figs(df, summ)
    # console report
    print(f"{'condition':20s} {'succ':>12s} {'p@3':>5s} {'p^3':>5s} {'viol':>5s} {'tools':>6s} {'llm':>5s} "
          f"{'replan':>6s} {'tok':>7s} {'lat':>6s}")
    for c in conds:
        s = summ[c]
        print(f"{c:20s} {s['success']['mean']:.3f}±{s['success']['sd']:.3f} {s.get('pass@3', 0):5.2f} "
              f"{s.get('pass^3', 0):5.2f} {s['n_violations']['mean']:5.2f} {s['tool_calls']['mean']:6.1f} "
              f"{s['llm_calls']['mean']:5.1f} {s['replans']['mean']:6.2f} {s['tokens']['mean']:7.0f} "
              f"{s['latency_s']['mean']:6.2f}  n={s['n_runs']} {s['terminated']}")
    print(per_case.round(2).to_string())
    for t in tests:
        print(f"{t['b']} - {t['a']} [{t['metric']}] d={t['delta']:+.3f} CI={t['ci'][0]:+.3f},{t['ci'][1]:+.3f} "
              f"{t['test']} p={t['p']:.4f} pH={t['p_holm']:.4f} {t['effect']}")
    print(json.dumps(err, indent=0))
    print("PRIMARY", json.dumps(prim, indent=0))
    print("EXAMPLES", json.dumps(examples, indent=0))
    print("RUN-LEVEL", json.dumps(runlevel, indent=0))
    print("COMPONENT", json.dumps(comp, indent=0, default=str))


if __name__ == "__main__":
    main()
