# AIMiniProjects — Stanford CS221 Artificial Intelligence (Spring 2026)

Team repository for the **AI Mini-Project Assignments** based on [Stanford CS221 (Spring 2026) Coursework](https://stanford-cs221.github.io/spring2026/#coursework).

- **Deadline:** **5th December 2026**
- **Presentations:** **14th December – 19th December 2026** (via Zoom)
- **Submission Platform:** MUELE (one shared Python Jupyter notebook + one shared theoretical PDF)

---

## Project Members & Task Division

There are **7 assignments** and **10 team members**. Heavy assignments (`Route planning`, `Controlling mountaincar`, and `Bayesian Networks`) are paired across **2 members each**, while the remaining 4 assignments are handled individually (**3 × 2 + 4 × 1 = 10 members**).

| # | Name | Reg. No. | Student No. | Assigned Task | Specific Scope | Status |
|---:|---|---|---|---|---|---|
| 1 | **AKASINGUZA DEBORAH** *(Lead / Repo Owner)* | `25/U/03318/EVE` | `2500703318` | **1. Foundations `[foundations]`** | Theory (Problems 1–3) & Programming (Problem 4a–4f) | **Completed** |
| 2 | **MAYANJA JUDITH** | `25/U/28752/EVE` | `2500728752` | **2. Sentiment classification `[sentiment]`** | Theory & Programming (Problems 1–5) | **Completed** |
| 3 | **GGUBYA GERALD** | `25/U/03370/EVE` | `2500703370` | **3. Route planning `[route]` (Part A)** | Theory & Programming (Problems 1–2: Grid City & Shortest Paths) | **Completed** |
| 4 | **BUKENYA DANIEL** | `25/U/03359/EVE` | `2500703359` | **3. Route planning `[route]` (Part B)** | Theory & Programming (Problems 3–4: Waypoints & A* Heuristics) | **Completed** |
| 5 | **WAMALA MACALVIN** | `25/U/29980/EVE` | `2500729980` | **4. Controlling mountaincar `[mountaincar]` (Part A)** | Theory & Programming (Problems 1–3: Value Iteration & Model-Based MC) | **Completed** |
| 6 | **MADETE HECTOR** | `24/U/25933/EVE` | `2400725933` | **4. Controlling mountaincar `[mountaincar]` (Part B)** | Theory & Programming (Problems 4–5: Q-Learning, Fourier Features & Safe Exploration) | **Completed** |
| 7 | **MARY MICHEAL ELIABA** | `25/X/03444/EVE` | `2500703444` | **5. Pac-Man `[pacman]`** | Theory & Programming (Problems 1–5: Minimax, Alpha-Beta, Expectimax, Evaluation & Alignment) | **Completed** |
| 8 | **MUTATINA CLIFFORD** | `25/U/29978/EVE` | `2500729978` | **6. Bayesian Networks `[bayesian]` (Part A)** | Theory & Programming (Problems 1–2: Basic Bayes & Sampling — Forward, Rejection, Gibbs) | **Completed** |
| 9 | **BAGONZA JULIUS** | `25/U/03352/EVE` | `2500703352` | **6. Bayesian Networks `[bayesian]` (Part B)** | Theory & Programming (Problems 3–4: MLE Estimation & EM Learning without Labels) | **Completed** |
| 10 | **KATO CALVIN MUTEBILE** | `25/U/03405/EVE` | `2500703405` | **7. From Language to Logic `[logic]`** | Theory & Programming (Problems 1–7: Propositional, FOL, Liar, Ints, Semantics & Soundness) | **Completed** |

---

## Repository Structure

```text
AIMiniProjects/
├── CS221_AI_Mini_Projects.ipynb   # Single master Jupyter notebook (all 7 programming tasks)
├── Theoretical_Solutions.md       # Single master theoretical write-up (export to PDF for MUELE)
├── README.md                      # Team roster, task division, and Git workflow
└── helpers/                       # Stanford CS221 support modules, datasets, and graders
    ├── hw1_foundations/
    ├── hw2_sentiment/
    ├── hw3_route/
    ├── hw4_mountaincar/
    ├── hw5_pacman/
    ├── hw6_bayesian/
    └── hw8_logic/
```

---

## Submission Requirements Checklist

1. Attempt **both theoretical and programming parts** for all 7 assignments.
2. Put **all theoretical parts in one PDF** (compiled from `Theoretical_Solutions.md`) and **all programming parts in one Python Jupyter notebook** (`CS221_AI_Mini_Projects.ipynb`).
3. Keep each assignment **numbered (`1.`–`7.`) and titled** identically across both the notebook and PDF.
4. Include **detailed documentation** (docstrings + comments) in all Python code for readability.
5. Keep **all 10 team members' details** at the beginning of the notebook (and PDF).
6. Upload the single notebook and PDF on **MUELE** (or zip the folder with `helpers/` and team details included if helper modules are bundled).
7. Deadline: **5th December 2026** | Zoom Presentations: **14th – 19th December 2026**.

---

## Git Workflow for Team Members

Because all 10 members contribute to the same `CS221_AI_Mini_Projects.ipynb` and `Theoretical_Solutions.md`, please follow this workflow carefully to avoid merge conflicts:

1. **Clone the repository (first time only):**
   ```bash
   git clone https://github.com/DebbieTrish/AIMiniProjects.git
   cd AIMiniProjects
   ```
2. **Always pull latest `main` and create a branch for your task:**
   ```bash
   git checkout main
   git pull origin main
   git checkout -b task-<number>-<yourname>
   ```
3. **Edit ONLY your assigned section:**
   - In `CS221_AI_Mini_Projects.ipynb`, edit only the code cells under your numbered assignment section (`2.` through `7.`). Do **not** run "Run All" and save outputs for unrelated sections before pushing, as notebook cell outputs cause noisy diffs.
   - Run and verify your own section using the `run_section_grader(...)` test cell at the bottom of your section.
   - Add your theoretical answers under your section in `Theoretical_Solutions.md`.
4. **Commit and push your branch, then open a Pull Request to `main`:**
   ```bash
   git add CS221_AI_Mini_Projects.ipynb Theoretical_Solutions.md
   git commit -m "Complete Section <N>: <Assignment Name> (<Your Name>)"
   git push -u origin task-<number>-<yourname>
   ```
5. **Reference Assignment Pages (Stanford CS221 Spring 2026):**
   - `1.` [Foundations](https://stanford-cs221.github.io/spring2026/assignments/hw1_foundations/index.html)
   - `2.` [Sentiment classification](https://stanford-cs221.github.io/spring2026/assignments/hw2_sentiment/index.html)
   - `3.` [Route planning](https://stanford-cs221.github.io/spring2026/assignments/hw3_route/index.html)
   - `4.` [Controlling mountaincar](https://stanford-cs221.github.io/spring2026/assignments/hw4_mountaincar/index.html)
   - `5.` [Pac-Man](https://stanford-cs221.github.io/spring2026/assignments/hw5_pacman/index.html)
   - `6.` [Bayesian Networks](https://stanford-cs221.github.io/spring2026/assignments/hw6_bayesian/index.html)
   - `7.` [From Language to Logic](https://stanford-cs221.github.io/spring2026/assignments/hw8_logic/index.html)
