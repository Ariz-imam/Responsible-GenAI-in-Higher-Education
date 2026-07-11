# Survey Instrument: Student Engagement with Generative AI Tools in Higher Education

**Status:** This is the design instrument used to (a) structure the synthetic dataset for this
methodology-demonstration repository, and (b) as the actual Google Form questionnaire to be
deployed for real data collection. Sections and item wording are aligned with constructs commonly
used in GenAI-in-education literature (TAM/UTAUT-style usage constructs, self-regulated learning,
academic integrity, AI literacy).

---

## Section A — Demographics & Context

| Code | Item | Type |
|------|------|------|
| A1 | Year of study | Categorical (1st, 2nd, 3rd, 4th, Postgrad) |
| A2 | Discipline/Branch | Categorical (CS/Engineering, Sciences, Social Sciences, Business, Humanities, Other) |
| A3 | Self-reported GPA/grade band | Ordinal (band) |
| A4 | Gender (optional, non-mandatory) | Categorical |
| A5 | Mode of study | Categorical (Full-time, Part-time) |

## Section B — GenAI Usage Behaviour

| Code | Item | Type |
|------|------|------|
| B1 | Which GenAI tools do you use? (ChatGPT, Copilot, Gemini, Claude, etc.) | Multi-select |
| B2 | How many hours/week do you use GenAI tools for study-related tasks? | Numeric |
| B3 | For which tasks do you use GenAI? (coding, writing, studying/revision, research, exam prep, translation, brainstorming) | Multi-select |
| B4 | How long have you been using GenAI tools for academic work? | Ordinal |

## Section C — Likert Scale Constructs (1 = Strongly Disagree, 5 = Strongly Agree)

**Confidence (CONF)**
- C1: I feel more confident tackling assignments after using GenAI tools.
- C2: I understand course topics better when I use GenAI tools to explain them.
- C3: Using GenAI tools reduces my anxiety about difficult coursework.

**Overreliance / Dependence (DEP)**
- C4: I rely on GenAI tools even for problems I could solve myself.
- C5: I find it hard to start an assignment without consulting a GenAI tool first.
- C6: I ask GenAI tools before asking my professor or peers.

**Verification / Critical Engagement (VER)**
- C7: I verify the accuracy of GenAI-generated answers before using them.
- C8: I cross-check GenAI outputs with other sources (textbooks, papers, professors).
- C9: I can usually tell when a GenAI tool has given me an incorrect answer.

**Academic Integrity Perception (INT)**
- C10: Using GenAI to generate part of an assignment without disclosure is a form of academic dishonesty.
- C11: My institution's policy on GenAI use is clear to me.
- C12: I am comfortable disclosing my GenAI use to instructors.

**Social/Belonging Impact (SOC)**
- C13: Using GenAI tools has reduced how often I collaborate with classmates.
- C14: I feel a stronger sense of belonging in courses that openly discuss AI tool use.

**AI Literacy (LIT)**
- C15: I feel equipped to evaluate the limitations of GenAI tools.
- C16: I have received formal guidance from my institution on responsible GenAI use.

## Section D — Open-Ended (Qualitative)

- D1: What are the biggest benefits you experience from using GenAI tools in your studies?
- D2: What concerns, if any, do you have about your own GenAI use?
- D3: Describe a situation where you decided *not* to use a GenAI tool, and why.
- D4: What would help you use GenAI tools more responsibly?

## Section E — Module/Resource Context (auxiliary data source, mirrors advert's "module information")

| Code | Item |
|------|------|
| E1 | Primary module/course this term most associated with GenAI use |
| E2 | Whether the module has an explicit GenAI use policy (Yes/No/Unsure) |
| E3 | Self-reported resource usage (library, office hours, peer study groups) frequency/week |

---

### Construct → Composite Score Mapping (used in statistics/ and ml/)

- `confidence_score` = mean(C1–C3)
- `dependence_score` = mean(C4–C6)
- `verification_score` = mean(C7–C9)
- `integrity_score` = mean(C10–C12)
- `social_score` = mean(C13–C14, C14 reverse-scored is NOT applied here — treated as direct)
- `literacy_score` = mean(C15–C16)

### Derived outcome label used for classification (ml/)

`responsible_use_label` = High-risk vs Responsible, defined via a composite
**Responsible AI Index (RAI)** (0–100), built from verification, integrity, literacy (positive
loadings) and dependence (negative loading) — see `statistics/responsible_ai_index.md`.
