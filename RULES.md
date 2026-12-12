# MortgageLens — Project Rules

**These rules are binding for every Claude Code session and every agent in this repo.** If a rule conflicts with a quick fix, the rule wins. If a rule seems wrong, stop and ask Daniel; don't quietly break it.

This is a living file. Add new rules at the bottom of the right section with the date, e.g. `- (2026-12-20) ...`. Never delete a rule without Daniel saying so.

Related files: `CLAUDE.md` (project context), `docs/PROJECT_BRIEF.md` (full spec), `docs/STYLE_GUIDE.md` (concrete code and notebook patterns taken from Daniel's coursework).

---

## 0. Collaboration over autonomy (most important rule)

Daniel makes the calls. Claude may do most of the work (~70%), but this is a collaboration, not a hand-off.

- 0.1 **Stop and ask Daniel before any significant decision**, including:
  - adding, dropping or changing a feature (model features or product features);
  - data cleaning choices: population filters, imputation, outlier handling, clipping/winsorizing, recoding, dropping columns or rows;
  - modeling choices: target definition, train/test split, which models to compare, imbalance strategy, the metric used to pick a winner, the decision threshold or cost matrix;
  - fairness analysis choices: reference groups, controls, how gaps are reported;
  - architecture or stack changes: new libraries, databases, hosting, repo structure;
  - anything shown to users: wording of findings, disclaimers, what the app claims.
- 0.2 **How to ask:** state the decision in one sentence, give 2–3 options with their trade-offs and real numbers where possible (e.g. "dropping rows with missing CLTV removes 18% of denials vs 4% of approvals"), say which one you recommend and why, then **wait for Daniel's explicit agreement**. Silence is not agreement.
- 0.3 **Ask clarifying questions whenever unsure** about intent, scope or the real-world meaning of a field. Daniel knows the real-world context; use it.
- 0.4 Small, reversible implementation details (variable names inside a function, refactors that change no behaviour, fixing a typo) do not need approval.
- 0.5 **Record every approved decision in `docs/DECISIONS.md`** (date, decision, options considered, why, approved by Daniel). Code that implements a decision references it: `# Decision D-007: drop reverse mortgages`.
- 0.6 Subagents cannot talk to Daniel directly. When a subagent hits a decision, it stops and returns `DECISION NEEDED` to the main session, which asks Daniel and passes the answer back.

## 1. Commits and GitHub activity

Goal: a GitHub contribution graph that shows steady, real work every day. Recruiters open the commits, so every commit must be real and readable.

- 1.1 Commit **small, meaningful units of work** as soon as each one works: one function plus its test, one SQL view, one notebook section, one chart, one doc section. Several commits a day is normal.
- 1.2 **Push at least once every working day**, and at the end of every session. Never end a session with unpushed commits.
- 1.3 Commit messages use the Conventional Commits style, in plain English, present tense:
  `feat(ingest): download HMDA rows per state and year`
  `fix(clean): treat 1111 as Exempt in CLTV`
  `docs(readme): add live link and demo GIF`
  Types: `feat`, `fix`, `data`, `model`, `sql`, `nb` (notebook), `docs`, `test`, `refactor`, `chore`, `ci`.
- 1.4 **Never fake activity.** No empty commits, no backdated commits, no whitespace-only commits, no auto-commit bots, no splitting one change into meaningless pieces. Recruiters can tell, and it undermines the whole portfolio.
- 1.5 Work on a short-lived branch per milestone step (`feat/ingest-ma`, `model/baseline-logit`), merge to `main` when tests pass. Each merged pull request gets a short description of what changed and why.
- 1.6 Never commit data files, `.env`, API keys, model binaries over 50 MB, or notebook outputs containing raw rows of data beyond a small sample.
- 1.7 At the start of each session, run `git status` and `git log --oneline -5`, and say what's unfinished from last time.
- 1.8 (2026-12-12) Commits, pull requests and repo files never credit Claude or any AI tool as author, co-author or contributor: no `Co-Authored-By` trailers, no "Generated with" footers. Daniel is the only author.

## 2. Ground everything in Daniel's own materials

- 2.1 Methods, model choices and code patterns must come from Daniel's course materials first: the **BA 810 lab notebooks** (Labs 2–12), the **BA 810 lecture slides**, his **HW2** notebook, and the books **ISLP**, **Hands-On Machine Learning (Géron)**, **Practical Statistics for Data Scientists**, and **Storytelling with Data**. Location: `COURSE_MATERIALS_DIR` (Daniel sets this path in `CLAUDE.md`).
- 2.2 When using a technique, name its source in a comment or markdown cell, e.g. `# Cost-based threshold, as in BA 810 Lab 4` or "Bootstrap CIs follow Lab 5 and ISLP §5.2."
- 2.3 If the course materials don't cover something (FastAPI, DuckDB, deployment, SHAP, fairness metrics), use the library's official docs, pick the simplest standard approach, and say so in the code.
- 2.4 Follow the patterns in `docs/STYLE_GUIDE.md`. They were extracted from the course notebooks so the project reads like an extension of his coursework, done at a professional level.

## 3. Clean, consistent, understandable code

- 3.1 **Readable beats clever.** No one-liners that need decoding, no deep nesting, no magic numbers. A classmate who took BA 810 should be able to follow every file.
- 3.2 **One way of doing each thing**, used everywhere: one naming scheme, one way to build pipelines, one way to load config, one way to log. See `docs/STYLE_GUIDE.md`. If a new pattern is needed, add it to the style guide first, then use it.
- 3.3 Every module starts with a docstring that says what it does, what it reads, and what it writes. Every public function has a docstring with Args / Returns, and type hints.
- 3.4 Functions do one thing and stay short (aim for under ~40 lines). Split anything longer into named steps.
- 3.5 Comments explain **why**, not what. Put the comment on the line above the code it explains.
- 3.6 Code must run from a clean clone with the documented commands (`uv run mortgagelens data`, `uv run mortgagelens train`, `uv run mortgagelens app`; Decision D-012). Pin dependencies. Seed every random process (`random_state=0` for splits, `random_state=42` for samplers and models, as in the labs).
- 3.7 Tools: `ruff` for lint and format, `pytest` for tests. Code is not done until both pass.
- 3.8 No dead code, commented-out blocks, or leftover debug prints in `main`.
- 3.9 (2026-12-12) All project settings live in `src/mortgagelens/config.py`: paths, URLs, tolerances, thresholds, retry limits and other `UPPER_SNAKE` constants. Other modules import them from there and define no module-level constants of their own. Name each one for exactly what it counts (`MAX_ATTEMPTS`, not `MAX_RETRIES`, if it includes the first try).
- 3.10 (2026-12-12) When a change makes a comment, doc line or logged decision wrong, the same change fixes it. Before handing off, search for the decision IDs and terms the change touches.
- 3.11 (2026-12-12) Code written only to work around a tool's quirk says in a comment what would break without it ("without this, X fails because Y"), not just what it does.
- 3.12 (2026-12-12) Every hard-coded number in a test gets a one-line comment saying what it counts and where it comes from.

## 4. Structure: make it obvious what happens where

- 4.1 **Separate concerns into clearly named files and folders**: ingest, clean, features, train, evaluate, predict, api, web. A reader should guess a file's job from its name.
- 4.2 **Notebooks are split into labeled sections**, in this order, each with a markdown header and a 1–3 sentence explanation of what the section does and why:
  1. Title + **Why this matters** (the real-world stakes, with a number)
  2. **Task** (one sentence)
  3. **Setup** (imports, config, paths)
  4. **Load data**
  5. **Explore** / **Clean** / **Model** / **Evaluate** (as relevant)
  6. **Findings** (plain-English takeaways)
  7. **Next steps** and **References**
- 4.3 One notebook per question. Number them: `01_data_quality.ipynb`, `02_eda_denial_rates.ipynb`, `03_baseline_logit.ipynb` ... Never one giant notebook.
- 4.4 Every code cell starts with a one-line comment naming its step (`# Split by year: train 2023-2024, test 2025`). Every important output is followed by a markdown cell interpreting it ("Denial rates climb from 12% to 41% as DTI passes 45%...").
- 4.5 Notebooks explore; `src/` is production. Once logic is reused or feeds the app, move it into `src/mortgagelens/` and import it.
- 4.6 Break concepts down. When a step uses an idea a reader may not know (calibration, SMOTE, adjusted odds ratio, leakage), add a short plain-English explanation the first time it appears.
- 4.7 (2026-12-12) Explain every HMDA term and code (LAR, LEI, `action_taken` codes, MSA/MD, CLTV, DTI, "Exempt" ...) the first time it appears in a module or notebook: a one-line meaning plus a pointer to the glossary in `docs/PROJECT_BRIEF.md` section 3. A new term goes into the glossary first, then into code.

## 5. Data and modeling integrity

- 5.1 Real HMDA data only. Never mock, simulate or invent rows or results. If data can't be downloaded, stop and report it.
- 5.2 Never use post-decision fields as features (see the banned list in `CLAUDE.md`). Protected attributes are for fairness analysis only.
- 5.3 Every number shown in the README, notebooks or app must be reproducible from code in the repo.
- 5.4 Evaluate with metrics suited to imbalance (PR-AUC, ROC-AUC, balanced accuracy, Brier, calibration), never accuracy alone.
- 5.5 State limitations plainly (no credit score in public HMDA; gaps are not proof of discrimination).

## 6. Agents and workflow

- 6.1 The project uses three subagents in `.claude/agents/`:
  - **coder**: writes and changes code, SQL, notebooks and tests.
  - **consistency-reviewer**: checks every change against these rules and `docs/STYLE_GUIDE.md`; read-only.
  - **clarity-reviewer**: checks that a newcomer can understand the change (docstrings, section structure, markdown explanations, naming); read-only.
- 6.2 Order for every unit of work: **agree the plan with Daniel (any decisions per rule 0) → coder → consistency-reviewer and clarity-reviewer (can run in parallel) → coder fixes every "must fix" → tests and lint pass → commit → push.**
- 6.3 Reviewers report findings as "must fix" or "suggestion", with file and line. Nothing is committed while a "must fix" is open.
- 6.4 When a review reveals a pattern that should be a rule, propose the new rule to Daniel and, once he agrees, add it here with a date.

## 7. Communication

- 7.1 Explain what you did in plain language, the way you'd explain it to a recruiter or classmate.
- 7.2 Before long downloads or training runs, say what will run and roughly how long.
- 7.3 When unsure about a product or modeling choice, ask Daniel with a recommendation; don't guess silently.

---

## Rules added later

<!-- Append new rules here with a date, or in the matching section above. -->
