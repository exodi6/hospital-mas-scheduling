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
        "Hospitals receive appointment requests as free text, and sometimes a doctor calls in sick and many "
        "appointments must be moved. In this project we test if a team of four LLM agents (patient matching, "
        "time-slot search, scheduling and review) does this better than one LLM agent and a non-agentic "
        "baseline (keyword parser and an exact CP-SAT solver). All three systems use the same scheduler tools, "
        "test cases, seeds and checker, and the two LLM systems use the same model, token budget and number of "
        "review rounds. We tested 24 cases (typical, hard, dynamic and infeasible) in three synthetic hospitals "
        "(576 runs in total). The four-agent system solved 95.8\\% of the runs, the single agent 93.1\\% and the "
        "baseline 83.3\\%, but these differences were not statistically significant. The team was the most "
        "consistent and used about the same tokens, but it was 2.2 times slower. When we removed the reviewer, "
        "success did not drop and tokens went down by 32\\%. When we used a weaker model only in the matching "
        "role, success dropped by 28 points. With the weaker model in all roles, the single agent got 75.0\\% "
        "and the team only 26.4\\%, because the reviewer and the scheduler kept sending the work back and "
        "forth. The LLMs helped most with events and with different wording. We share the code, the cases and "
        "all the run traces."
    ),
    "FINDINGS": (
        "In short, with a good model the four-agent system was the most consistent (95.8\\%), but it was not "
        "clearly better than the single agent (93.1\\%) or the baseline (83.3\\%), so H1 is not supported. It "
        "used about the same tokens (H2 is supported) but was 2.2 times slower. The reviewer added cost but not "
        "correctness (first part of H3 not supported), and the matching role was the most affected by a weaker "
        "model (second part supported). With the weaker model the team did much worse than the single agent "
        "(26.4\\% vs 75.0\\%)."
    ),
    "FEASIBLE": "9 (median 6, range 2--35)",
}


def main():
    commit = sys.argv[sys.argv.index("--commit") + 1] if "--commit" in sys.argv else "see repository"
    meta = {"authors": "[Member~1 Name, ID], [Member~2 Name, ID], [Member~3 Name, ID]", "university": "[University]",
            "contrib": "[Member~1]: [role]. [Member~2]: [role]. [Member~3]: [role]. Fill in paper/authors.json.", "repo": "https://github.com/looly110033-eng/hospital-mas-scheduling"}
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
