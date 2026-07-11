"""
generate_synthetic_data.py
============================================================
SYNTHETIC DATA — METHODOLOGY DEMONSTRATION ONLY.

This script generates a simulated dataset matching the structure of the
questionnaire in survey/questionnaire.md. It is explicitly NOT real student
data. It exists to let the full analysis pipeline (statistics, ML, NLP,
explainability, dashboard) be built and validated end-to-end before real
data collection is complete.

Design choice: rather than pure random noise, response patterns are drawn
from a latent-variable model with realistic correlation structure (e.g.,
higher dependence -> lower verification; higher literacy -> higher
verification; discipline and year-of-study shift usage intensity) so that
the statistics (Cronbach's alpha, correlations, Sequential Path Analysis (regression-based), classifiers)
produce non-trivial, defensible results rather than pure noise.
============================================================
"""

import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)
N = 420  # target sample size, comparable to a realistic institutional survey

OUT_DIR = Path(__file__).parent
OUT_DIR.mkdir(exist_ok=True)

# ------------------------------------------------------------------
# 1. Demographics
# ------------------------------------------------------------------
years = RNG.choice(
    ["1st Year", "2nd Year", "3rd Year", "4th Year", "Postgraduate"],
    size=N, p=[0.22, 0.22, 0.20, 0.16, 0.20]
)
disciplines = RNG.choice(
    ["CS/Engineering", "Sciences", "Social Sciences", "Business", "Humanities"],
    size=N, p=[0.32, 0.18, 0.20, 0.18, 0.12]
)
gpa_band = RNG.choice(
    ["<60%", "60-69%", "70-79%", "80-89%", "90%+"],
    size=N, p=[0.05, 0.20, 0.38, 0.28, 0.09]
)
gender = RNG.choice(["Female", "Male", "Non-binary/Other", "Prefer not to say"],
                     size=N, p=[0.46, 0.46, 0.03, 0.05])
mode = RNG.choice(["Full-time", "Part-time"], size=N, p=[0.88, 0.12])

# ------------------------------------------------------------------
# 2. Latent traits (drive correlated Likert responses)
# ------------------------------------------------------------------
# Discipline effect: CS/Engineering students use GenAI more for coding tasks,
# tend to verify more (technical checking habits); Humanities skew toward
# writing tasks and slightly lower verification on factual claims.
disc_usage_shift = pd.Series(disciplines).map({
    "CS/Engineering": 0.35, "Sciences": 0.15, "Social Sciences": 0.0,
    "Business": 0.05, "Humanities": -0.10
}).values

year_shift = pd.Series(years).map({
    "1st Year": -0.15, "2nd Year": 0.0, "3rd Year": 0.05,
    "4th Year": 0.10, "Postgraduate": 0.20
}).values

# Latent "AI literacy" trait — increases with year of study, weak +noise
literacy_latent = 0.5 * year_shift + RNG.normal(0, 0.6, N)

# Latent "usage intensity" trait
usage_latent = 0.6 * disc_usage_shift + 0.3 * year_shift + RNG.normal(0, 0.7, N)

# Dependence rises with usage intensity, falls with literacy
dependence_latent = 0.55 * usage_latent - 0.35 * literacy_latent + RNG.normal(0, 0.5, N)

# Verification rises with literacy, falls with dependence
verification_latent = 0.5 * literacy_latent - 0.4 * dependence_latent + RNG.normal(0, 0.5, N)

# Confidence rises modestly with usage, but only where verification is present
confidence_latent = 0.35 * usage_latent + 0.25 * verification_latent + RNG.normal(0, 0.6, N)

# Integrity perception rises with literacy
integrity_latent = 0.45 * literacy_latent + RNG.normal(0, 0.6, N)

# Social/belonging: mildly reduced by dependence
social_latent = -0.3 * dependence_latent + RNG.normal(0, 0.6, N)


def latent_to_likert(latent, n_items, item_noise=0.55, reverse_last=False):
    """Convert a latent trait into n_items correlated 1-5 Likert responses."""
    items = []
    for i in range(n_items):
        raw = latent + RNG.normal(0, item_noise, N)
        # scale to ~1-5 range centered at 3
        scaled = 3 + raw * 1.15
        item = np.clip(np.round(scaled), 1, 5).astype(int)
        items.append(item)
    return items


conf_items = latent_to_likert(confidence_latent, 3)
dep_items = latent_to_likert(dependence_latent, 3)
ver_items = latent_to_likert(verification_latent, 3)
int_items = latent_to_likert(integrity_latent, 3)
soc_items = latent_to_likert(social_latent, 2)
lit_items = latent_to_likert(literacy_latent, 2)

# ------------------------------------------------------------------
# 3. Usage behaviour (hours/week, tasks, tools)
# ------------------------------------------------------------------
hours_week = np.clip(
    (usage_latent * 3.2 + 6 + RNG.normal(0, 2.5, N)), 0, 30
).round(1)

tools_pool = ["ChatGPT", "Microsoft Copilot", "Google Gemini", "Claude", "Perplexity"]
def sample_tools():
    k = RNG.choice([1, 2, 3], p=[0.45, 0.4, 0.15])
    return ", ".join(RNG.choice(tools_pool, size=k, replace=False))
tools_used = [sample_tools() for _ in range(N)]

tasks_pool = ["Coding", "Studying/Revision", "Writing/Essays", "Research",
              "Exam Prep", "Translation", "Brainstorming"]
def sample_tasks(discipline):
    base_p = {"CS/Engineering": [0.85, 0.5, 0.3, 0.4, 0.5, 0.1, 0.4],
              "Sciences": [0.3, 0.6, 0.4, 0.55, 0.5, 0.1, 0.4],
              "Social Sciences": [0.1, 0.55, 0.7, 0.6, 0.45, 0.15, 0.5],
              "Business": [0.15, 0.5, 0.65, 0.5, 0.45, 0.1, 0.55],
              "Humanities": [0.05, 0.45, 0.8, 0.55, 0.4, 0.2, 0.5]}[discipline]
    chosen = [t for t, p in zip(tasks_pool, base_p) if RNG.random() < p]
    if not chosen:
        chosen = [RNG.choice(tasks_pool)]
    return ", ".join(chosen)
tasks = [sample_tasks(d) for d in disciplines]

usage_duration = RNG.choice(
    ["< 3 months", "3-6 months", "6-12 months", "1-2 years", "2+ years"],
    size=N, p=[0.08, 0.14, 0.22, 0.30, 0.26]
)

# ------------------------------------------------------------------
# 4. Module / resource-usage context (mirrors advert's "module info")
# ------------------------------------------------------------------
modules_pool = {
    "CS/Engineering": ["Data Structures", "Machine Learning", "Software Engineering", "Systems Programming"],
    "Sciences": ["Statistics I", "Organic Chemistry", "Physics Lab", "Biology Research Methods"],
    "Social Sciences": ["Research Methods", "Social Psychology", "Political Analysis", "Sociology Theory"],
    "Business": ["Financial Accounting", "Marketing Analytics", "Operations Management", "Business Statistics"],
    "Humanities": ["Modern Literature", "History Seminar", "Philosophy of Mind", "Linguistics"],
}
module_assoc = [RNG.choice(modules_pool[d]) for d in disciplines]
module_policy = RNG.choice(["Yes", "No", "Unsure"], size=N, p=[0.30, 0.35, 0.35])
resource_usage_week = np.clip(RNG.poisson(2.2, N) - (usage_latent * 0.6).astype(int), 0, 10)

# ------------------------------------------------------------------
# 5. Open-ended responses (templated synthetic text w/ variation)
# ------------------------------------------------------------------
benefit_templates = [
    "It saves me a lot of time when {task}.",
    "It helps me understand difficult concepts by explaining them in simpler terms.",
    "I use it to get unstuck quickly instead of waiting for office hours.",
    "It gives me a starting point when I don't know how to begin an assignment.",
    "It helps me practice and check my {task} work.",
    "It's like having a tutor available at 2am before deadlines.",
    "It improves my writing by suggesting clearer phrasing.",
    "It helps me debug code much faster than searching forums.",
]
concern_templates = [
    "I worry I'm becoming too dependent on it and not thinking things through myself.",
    "Sometimes it gives confidently wrong answers and I almost didn't catch it.",
    "I'm not always sure where the line is between help and academic dishonesty.",
    "I worry my critical thinking skills are getting weaker.",
    "I don't fully trust the accuracy for specialised topics.",
    "I feel guilty using it without knowing if it's officially allowed.",
    "I'm concerned about relying on it during exams where I won't have access.",
    "It's hard to tell how much is too much use.",
]
avoid_templates = [
    "During an in-class test I didn't use it because it felt like cheating.",
    "For my thesis literature review I avoided it because I needed original analysis.",
    "When learning a brand-new concept for the first time I try to struggle with it myself first.",
    "In a group project I avoided it to make sure everyone contributed equally.",
    "For a proctored exam I obviously couldn't and wouldn't use it.",
    "When my professor explicitly banned it for an assignment I didn't use it.",
]
suggestion_templates = [
    "Clearer guidelines from my department on what's allowed would help a lot.",
    "A short training session on responsible AI use at the start of term would help.",
    "I'd like professors to be more open about when AI use is acceptable.",
    "Better AI-literacy content built into the course would help.",
    "I think requiring disclosure of AI use would encourage more responsible habits.",
    "Some kind of institutional AI-use policy that's actually enforced would help.",
]


def build_open_ended(task_str):
    task = task_str.split(",")[0].strip().lower()
    b = RNG.choice(benefit_templates).format(task=task)
    c = RNG.choice(concern_templates)
    a = RNG.choice(avoid_templates)
    s = RNG.choice(suggestion_templates)
    return b, c, a, s

open_ended = [build_open_ended(t) for t in tasks]
d1_benefit = [o[0] for o in open_ended]
d2_concern = [o[1] for o in open_ended]
d3_avoid = [o[2] for o in open_ended]
d4_suggestion = [o[3] for o in open_ended]

# ------------------------------------------------------------------
# 6. Assemble DataFrame
# ------------------------------------------------------------------
df = pd.DataFrame({
    "response_id": [f"R{str(i+1).zfill(4)}" for i in range(N)],
    "year_of_study": years,
    "discipline": disciplines,
    "gpa_band": gpa_band,
    "gender": gender,
    "study_mode": mode,
    "tools_used": tools_used,
    "hours_per_week": hours_week,
    "tasks_used_for": tasks,
    "usage_duration": usage_duration,
    "C1_confidence_assignments": conf_items[0],
    "C2_confidence_understanding": conf_items[1],
    "C3_confidence_anxiety_reduction": conf_items[2],
    "C4_dependence_couldsolve": dep_items[0],
    "C5_dependence_startassignment": dep_items[1],
    "C6_dependence_askAIfirst": dep_items[2],
    "C7_verification_checkaccuracy": ver_items[0],
    "C8_verification_crosscheck": ver_items[1],
    "C9_verification_detecterror": ver_items[2],
    "C10_integrity_dishonesty": int_items[0],
    "C11_integrity_policyclarity": int_items[1],
    "C12_integrity_disclosurecomfort": int_items[2],
    "C13_social_reducedcollab": soc_items[0],
    "C14_social_belonging": soc_items[1],
    "C15_literacy_evaluatelimits": lit_items[0],
    "C16_literacy_formalguidance": lit_items[1],
    "module_associated": module_assoc,
    "module_has_genai_policy": module_policy,
    "resource_usage_per_week": resource_usage_week,
    "D1_benefits": d1_benefit,
    "D2_concerns": d2_concern,
    "D3_avoidance_example": d3_avoid,
    "D4_suggestions": d4_suggestion,
})

df.to_csv(OUT_DIR / "survey_responses_synthetic.csv", index=False)
print(f"Generated {len(df)} synthetic survey responses.")
print(df.head(3).T)
