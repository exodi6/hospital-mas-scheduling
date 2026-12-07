# Multi-Agent LLM Hospital Appointment Scheduling - a controlled comparison

University of Jeddah | CPCS683 Multi-Agent Systems | Team 4 | Final project (M6–M8)

**Research question.** Does a four-agent LLM pipeline (Patient Matching -> Time-Slot -> Scheduling -> Reviewer)
handle free-text hospital appointment requests and disruption events better than **(a)** a single LLM agent
with the same model, tools, token budget and review rounds, and **(b)** a non-agentic baseline
(rule-based request parser + exact OR-Tools CP-SAT optimiser)? What does it cost, and which agent drives the result?

All three systems run on the **same 24 golden cases x the same 3 seeds** and are scored by the **same automated
checker**. The LLM agents call the deterministic scheduler as a tool (they never invent slots).

## Results at a glance (24 cases x 3 seeds = 72 runs per condition, 576 runs in total)

| Condition | Success (mean ± SD over seeds) | pass^3 | Tokens / case | Cost / case | Latency / case |
|---|---|---|---|---|---|
| NA - rules + CP-SAT | 0.833 ± 0.000 | 0.83 | 0 | $0 | < 0.01 s |
| SA-A - single agent | 0.931 ± 0.024 | 0.88 | 9,967 | $0.0043 | 6.8 s |
| **MAS-A - four agents** | **0.958 ± 0.000** | **0.96** | 10,624 | $0.0052 | 15.2 s |
| MAS-A without reviewer | 0.972 ± 0.024 | 0.96 | 7,211 | $0.0036 | 11.1 s |
| MAS-A without matching agent | 0.986 ± 0.024 | 0.96 | 9,130 | $0.0044 | 12.5 s |
| MAS, model B in matching only | 0.681 ± 0.087 | 0.50 | 17,704 | $0.0059 | 18.7 s |
| SA-B - single agent, model B | 0.750 ± 0.042 | 0.67 | 16,933 | $0.0028 | 10.1 s |
| MAS-B - four agents, model B | 0.264 ± 0.024 | 0.12 | 31,903 | $0.0057 | 34.9 s |

* **MAS-A vs SA-A:** +2.8 points, 95% CI [-9.7, +15.3], McNemar p = 1.0 -> the difference is not significant; the team is
  more consistent across seeds but 2.2x slower at similar tokens.
* **vs NA:** both LLM systems win mainly on disruption events (dynamic tier: 1.00 / 0.94 vs 0.50).
* **Ablations:** removing the reviewer costs no accuracy and saves 32% of tokens; a weaker model in the
  matching role alone costs 28 points.
* **Weaker model:** the result is reversed - single agent 75.0% vs team 26.4% (p < .001), mostly reviewer and scheduler loops.
* **Component level:** the matching agent (model A) gets the specification fully right in 90.5% of booking runs
  (NA parser 92.9%, model B 40.5%); the single agent's self-check flagged 0 of its 5 failures, the reviewer 2 of 3.

**All the code in one notebook (M4 to M8, with outputs):** [`notebooks/Full_Project_M4_to_M8.ipynb`](notebooks/Full_Project_M4_to_M8.ipynb)

Report: [`paper/Team4_Final_Report.pdf`](paper/Team4_Final_Report.pdf) |
Slides: [`paper/Team4_Final_Presentation.pptx`](paper/Team4_Final_Presentation.pptx)

---

## 1. Quick start (third-party reproduction)

Requirements: Python 3.10+ (tested on 3.13), Windows/macOS/Linux.
Tested with openai 3.65, ortools 9.15, numpy 2.5, pandas 3.1, scipy 1.18, statsmodels 0.15, matplotlib 3.11, pytest 9.2.

```bash
git clone https://github.com/looly110033-eng/hospital-mas-scheduling.git
cd hospital-mas-scheduling
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Easy way (from the ZIP file, no API key)

1. Install Python 3.10 or newer (on Windows tick "Add python.exe to PATH").
2. Extract the whole ZIP.
3. Windows: double-click `run_windows.bat` and choose from the menu. Mac/Linux: `bash run_mac_linux.sh`.

The first run installs the packages (needs internet, 5 to 20 minutes on a slow connection). After that it works without internet.
The demo, the tests and the results use the saved LLM responses.

### Reproduce every number **without any API key** (replay the saved runs)

All LLM responses of the reported runs are stored in `runs/cache/`, and every run's full trace in `runs/logs/`.

```bash
python -m pytest -q                 # 15 tests: golden set, checker, tools, baseline, offline replay, paper numbers
python analyze.py                   # rebuilds results/summary.json, results/*.csv, results/figs/*
HMS_OFFLINE=1 python run_experiments.py --all --force   # re-executes every run from the cache (no network)
```

(`HMS_OFFLINE=1` makes any cache miss an error, so it proves the numbers come from the saved responses.
On Windows PowerShell: `$env:HMS_OFFLINE=1`.)

### Run the systems live

```bash
cp .env.example .env                # put an OpenAI API key in .env
python demo.py --case H04           # one case through all three systems, with the agent trace and the score
python demo.py --random             # a random golden case (for the live demo)
python run_experiments.py --conditions NA SA-A MAS-A --workers 4
```

Never commit `.env` (it is in `.gitignore`).

## 2. What is in the repository

| Path | Content |
|---|---|
| `hms/world.py` | Synthetic hospital: 20 doctors x 10 specialties, Mon 14 – Sat 19 Sep 2026, hourly slots, seeded pre-booking load (generator ported from our M4/M5 notebook) |
| `hms/tools.py` | Deterministic scheduler tools shared by all systems: `list_doctors`, `search_slots`, `check_assignment`, `book_appointment`, `reschedule_appointment`, `cancel_appointment`, `get_patient_appointments`, `get_doctor_appointments`, `decline_request` |
| `hms/cases.py` | **Golden set**: 24 hand-written free-text requests/events with hidden ground-truth specifications (6 typical, 8 hard, 6 dynamic, 4 infeasible) |
| `hms/dev_cases.py` | 3 development requests used to write the prompts (never reported) |
| `hms/harness.py` | Case setup, independent checker, exact oracle (proves a correct answer exists / does not exist) |
| `hms/nonagentic.py` | Non-agentic baseline: regex/keyword parser + OR-Tools CP-SAT optimiser |
| `hms/agents.py` | Single LLM agent (ReAct tool loop + self-check) and the four-agent pipeline (+ ablation variants); all prompts |
| `hms/llm.py` | OpenAI-compatible client, token/latency/cost meter, response cache |
| `hms/runner.py` | Conditions table and one-run executor |
| `run_experiments.py` | Runs conditions x cases x seeds (resumable) |
| `analyze.py` | Tables, paired statistics (bootstrap CI, McNemar, Wilcoxon, Holm), error codebook counts, figures |
| `demo.py` | Live demo with trace |
| `runs/logs/<condition>/<seed>/<case>.json` | Full trace of every run (agent messages, tool calls, score) |
| `runs/cache/` | Saved LLM responses (replay) |
| `results/` | `summary.json`, `all_runs.csv`, `success_per_case.csv`, `figs/` |
| `paper/` | IEEE report source (`main.tex` + `sec_*.tex`, `references.bib`; `python paper/build_paper.py` builds it with Tectonic), the PDF, the slides (`build_slides.py` fills the course template) |
| `runs/pilot_gemini/` | Stopped Gemini free-tier pilot (quota ran out); kept for transparency, not reported |
| `notebooks/Full_Project_M4_to_M8.ipynb` | The full project in one notebook. Part 1: our M4/M5 rule-based baseline. Part 2: the final project (same code as `hms/` and `analyze.py`, 576 runs, results) |

## 3. Conditions

| Name | System | Model(s) |
|---|---|---|
| `NA` | Non-agentic: rule parser + CP-SAT | none |
| `SA-A` | Single agent, all tools, 1 agent does everything + self-check (<= 2 rounds) | A |
| `MAS-A` | Matching -> Time-Slot -> Scheduling -> Reviewer (<= 2 re-plan rounds) | A in every role |
| `MAS-A-noReviewer` | ablation: reviewer removed | A |
| `MAS-A-noMatching` | ablation: matching agent removed (time-slot agent reads the raw text) | A |
| `MAS-matchB` | model B in the matching role only | B (matching) + A |
| `SA-B`, `MAS-B` | second LLM | B |

Model A = `gpt-4.1-mini-2025-04-14`, model B = `gpt-4o-mini-2024-07-18` (OpenAI API, temperature 0, seed = run seed).
Held constant across LLM conditions: tools, golden set, seeds (42, 7, 99), token budget (60k tokens/case),
review rounds (T_max = 2), scorer.

## 4. Metrics

* **Success** (primary): the final schedule satisfies every hard constraint of the request (specialty, doctor,
  day, time), every structural rule (free slot, capacity, availability, no double-booking), changes nothing
  unrelated - or, for infeasible requests, nothing is booked and the request is declined.
* pass@3 / pass^3 over the three seeds, constraint violations per case, preference regret vs. the exact optimum.
* **Trajectory**: LLM calls, tool calls, rejected tool calls, re-plans, reviewer/self-check rejections per case.
* **Cost**: tokens per case, list-price USD estimate, latency per case (rate-limit waits excluded and reported separately).

## 5. Data and responsible use

All data are synthetic (no real patients, doctors or hospitals; doctor names are invented). The golden set and
the generator are released under the MIT licence with the code. The system is a research prototype for
non-clinical *scheduling* only: it does not triage, prioritise urgency or give medical advice, and must not be
used to book real patients without human review. See the Responsible Use section of the report.

## 6. Team

| Member | Contribution |
|---|---|
| Laila Almarhabi | Responsible for the system design, the scheduler tools, the single agent and the four-agent system, and the GitHub repository |
| Noof Alharbi | Responsible for the synthetic hospital, the golden set, the checker and the non-agentic baseline |
| Ghala Alharbi | Responsible for the experiments, the statistics, the error analysis and figures, and the related work |
