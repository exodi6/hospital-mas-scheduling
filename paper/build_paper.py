"""Assemble paper/build/main.tex from the section files and compile it.

    python paper/build_paper.py [--commit HASH]

Author names, university and contributions are read from paper/authors.json if it exists
(placeholders otherwise). Needs the Tectonic LaTeX engine on PATH (or TECTONIC=path).
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "build"

FILL = {
    "ABSTRACT": (
        "Hospital appointment requests arrive as free text, and disruption events such as a doctor calling in "
        "sick require several appointments to be moved at once. We ask whether a team of specialised LLM agents "
        "(patient matching, time-slot search, scheduling, review) handles such requests better than a single "
        "tool-using LLM agent and a non-agentic baseline (keyword parser plus an exact CP-SAT optimiser), when "
        "all three use the same deterministic scheduler tools, golden set, seeds and scorer, and the two LLM "
        "systems share the model, token budget and number of review rounds. On 24 hand-specified cases "
        "(typical, hard, dynamic, infeasible) in three seeded synthetic hospitals (576 runs), the four-agent "
        "pipeline solved 95.8\\% of runs, the single agent 93.1\\% and the baseline 83.3\\%; neither "
        "difference was statistically reliable. The team was the most consistent system and used similar "
        "tokens (1.07$\\times$) but took 2.2$\\times$ longer. Ablations showed that removing the reviewer cost "
        "no correctness and saved 32\\% of tokens, while a weaker model in the matching role alone lowered "
        "success by 28 points. With the weaker model in every role the ranking inverted: the single agent "
        "solved 75.0\\% and the team 26.4\\%, caught in reviewer--scheduler loops. LLMs helped most on "
        "disruption events and paraphrase; the team's extra checks did not pay off without the authority to "
        "repair the specification. Code, cases and all traces are released."
    ),
    "FINDINGS": (
        "\\textbf{Findings in brief.} With a capable model the pipeline was the most consistent system "
        "(95.8\\%) but not reliably better than the single agent (93.1\\%) or the baseline (83.3\\%), so H1 is "
        "not supported; it used about the same tokens (H2 supported) at 2.2$\\times$ the latency. The reviewer "
        "added cost and no correctness (H3, first part, not supported), while the matching role was the most "
        "sensitive to a weaker model (supported). With the weaker model the team collapsed (26.4\\% vs "
        "75.0\\% for the single agent)."
    ),
    "FEASIBLE": "9 (median 6, range 2--35)",
}


def main():
    commit = sys.argv[sys.argv.index("--commit") + 1] if "--commit" in sys.argv else "see repository"
    meta = {"authors": "[Member~1 Name, ID], [Member~2 Name, ID], [Member~3 Name, ID]", "university": "[University]",
            "contrib": "[Member~1]: [role]. [Member~2]: [role]. [Member~3]: [role]. Fill in paper/authors.json.", "repo": "https://github.com/exodi6/hospital-mas-scheduling"}
    if (HERE / "authors.json").exists():
        meta.update(json.loads((HERE / "authors.json").read_text(encoding="utf-8")))
    OUT.mkdir(exist_ok=True)
    body = []
    for name in ["sec_front", "sec_method", "sec_results"]:
        body.append((HERE / f"{name}.tex").read_text(encoding="utf-8"))
    body.append("\\bibliographystyle{IEEEtran}\n\\bibliography{references}\n")
    body.append((HERE / "sec_appendix.tex").read_text(encoding="utf-8"))
    tex = (HERE / "main.tex").read_text(encoding="utf-8").replace("%%BODY%%", "\n".join(body))
    for k, v in FILL.items():
        tex = tex.replace(f"%%{k}%%", v)
    tex = (tex.replace("%%AUTHORS%%", meta["authors"]).replace("%%UNIVERSITY%%", meta["university"])
              .replace("%%CONTRIB%%", meta["contrib"]).replace("%%REPO%%", meta["repo"])
              .replace("%%COMMIT%%", commit))
    (OUT / "main.tex").write_text(tex, encoding="utf-8")
    shutil.copy(HERE / "references.bib", OUT / "references.bib")
    figs = OUT / "figs"
    figs.mkdir(exist_ok=True)
    for f in (ROOT / "results" / "figs").glob("*.pdf"):
        shutil.copy(f, figs / f.name)
    exe = os.environ.get("TECTONIC", "tectonic")
    subprocess.run([exe, "-X", "compile", "main.tex"], cwd=OUT, check=True)
    print("built", OUT / "main.pdf")


if __name__ == "__main__":
    main()
