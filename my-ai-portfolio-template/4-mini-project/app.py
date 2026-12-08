import os
import json
import re
from pathlib import Path

import pandas as pd
import streamlit as st

# ------------------------------------------------------------
# Student Career Readiness Analyzer
# Single-file Streamlit application using Groq API
# ------------------------------------------------------------

st.set_page_config(
    page_title="Student Career Readiness Analyzer",
    page_icon="🎓",
    layout="wide",
)

REQUIRED_COLUMNS = [
    "student_id",
    "branch",
    "cgpa",
    "aptitude_score",
    "coding_score",
    "skills",
    "target_role",
]

# Role skill requirements provide a grounded comparison baseline.
# Groq can refine the analysis, but it should not invent a different role.
ROLE_SKILLS = {
    "Software Developer": [
        "Python", "Java", "C++", "SQL", "Git", "Data Structures",
        "Algorithms", "Object-Oriented Programming",
    ],
    "Data Analyst": [
        "Python", "SQL", "Excel", "Power BI", "Statistics", "Tableau",
        "Data Visualization",
    ],
    "AI/ML Engineer": [
        "Python", "Machine Learning", "Deep Learning", "TensorFlow",
        "NumPy", "SQL", "Pandas",
    ],
    "Web Developer": [
        "HTML", "CSS", "JavaScript", "React", "Node.js", "Git",
        "Responsive Design",
    ],
    "Embedded Systems Engineer": [
        "C", "C++", "Arduino", "Microcontrollers", "Embedded C",
        "PCB Design", "Communication Protocols",
    ],
    "Mechanical Design Engineer": [
        "AutoCAD", "SolidWorks", "CATIA", "ANSYS", "GD&T",
        "3D Modeling", "Engineering Drawing",
    ],
    "Electrical Engineer": [
        "MATLAB", "PLC", "Circuit Design", "Power Systems",
        "AutoCAD", "Electrical Machines",
    ],
    "Civil Engineer": [
        "AutoCAD", "Revit", "STAAD.Pro", "Surveying", "Estimation",
        "Structural Analysis",
    ],
    "Cybersecurity Analyst": [
        "Python", "Linux", "Networking", "Wireshark",
        "Ethical Hacking", "SQL", "Security Fundamentals",
    ],
    "Cloud Engineer": [
        "AWS", "Azure", "Linux", "Docker", "Kubernetes",
        "Python", "Networking",
    ],
}

RESOURCE_TYPES = [
    "Online course",
    "Hands-on project",
    "Documentation",
    "Video tutorial",
    "Practice exercises",
    "Certification",
    "Workshop",
]


def normalize_skill(skill):
    """Normalize a skill for case-insensitive matching."""
    return re.sub(r"\s+", " ", str(skill).strip().lower())


def parse_skills(value):
    """Convert semicolon-separated skills into a clean list."""
    if pd.isna(value):
        return []
    return list(dict.fromkeys(
        item.strip() for item in str(value).split(";") if item.strip()
    ))


def get_role_skills(role):
    """Return known role skills, with a safe fallback for new roles."""
    return ROLE_SKILLS.get(str(role), [])


def calculate_readiness(student):
    """
    Calculate a transparent readiness score out of 100.
    Components: CGPA 20%, aptitude 25%, coding 30%, skill coverage 25%.
    """
    cgpa = max(0, min(10, float(student["cgpa"]))) * 10
    aptitude = max(0, min(100, float(student["aptitude_score"])))
    coding = max(0, min(100, float(student["coding_score"])))

    required = get_role_skills(student["target_role"])
    current = {normalize_skill(s) for s in parse_skills(student["skills"])}
    if required:
        coverage = (
            sum(normalize_skill(skill) in current for skill in required)
            / len(required)
        ) * 100
    else:
        # For an unfamiliar role, use a neutral skill-coverage estimate.
        coverage = min(100, len(current) * 12.5)

    score = (cgpa * 0.20) + (aptitude * 0.25) + (coding * 0.30) + (coverage * 0.25)
    return round(max(0, min(100, score)), 1), round(coverage, 1)


def local_analysis(student):
    """Fallback analysis used when Groq is not configured or unavailable."""
    role = str(student["target_role"])
    current_skills = parse_skills(student["skills"])
    required_skills = get_role_skills(role)
    current_normalized = {normalize_skill(s) for s in current_skills}

    missing = [
        skill for skill in required_skills
        if normalize_skill(skill) not in current_normalized
    ]

    score, coverage = calculate_readiness(student)

    if score >= 80:
        opening = "You have a strong foundation for your target role."
    elif score >= 60:
        opening = "You are making good progress toward your target role."
    else:
        opening = "You have a starting foundation and clear opportunities to grow."

    if missing:
        focus = ", ".join(missing[:4])
        report = (
            f"{opening} Your current skills cover about {coverage:.0f}% of the "
            f"listed skills for {role}. Focus next on {focus}. Build small "
            "projects and practise consistently; steady progress will improve "
            "your confidence and job readiness."
        )
    else:
        report = (
            f"{opening} You currently match all skills in our baseline for "
            f"{role}. Strengthen them with practical projects, interview "
            "practice, and a portfolio that demonstrates what you can do."
        )

    learning_skills = missing[:3]
    if len(learning_skills) < 3:
        extras = [
            skill for skill in required_skills
            if normalize_skill(skill) in current_normalized
        ]
        for skill in extras:
            if skill not in learning_skills:
                learning_skills.append(skill)
            if len(learning_skills) == 3:
                break

    if not learning_skills:
        learning_skills = ["Role-specific project", "Problem solving", "Interview preparation"]

    resource_plan = [
        "Online course",
        "Hands-on project",
        "Practice exercises",
    ]
    learning_path = [
        {
            "step": i + 1,
            "skill": learning_skills[i],
            "resource_type": resource_plan[i],
        }
        for i in range(3)
    ]

    return {
        "missing_skills": missing,
        "readiness_report": report[:1200],
        "learning_path": learning_path,
        "analysis_source": "Local baseline (Groq not used)",
    }


def extract_json(text):
    """Extract a JSON object from a model response, including fenced output."""
    cleaned = str(text).strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise ValueError("The AI response did not contain valid JSON.")


def groq_analysis(student, api_key, model):
    """Ask Groq to identify skill gaps and produce the report and 3-step path."""
    try:
        from groq import Groq
    except ImportError as exc:
        raise RuntimeError(
            "The Groq package is not installed. Run: pip install groq"
        ) from exc

    role = str(student["target_role"])
    current_skills = parse_skills(student["skills"])
    required_skills = get_role_skills(role)
    score, coverage = calculate_readiness(student)

    client = Groq(api_key=api_key)

    prompt = f"""
You are a supportive student career-readiness coach.
Analyze this student's skills for their chosen target role.

Student:
- Target role: {role}
- Current skills: {json.dumps(current_skills)}
- Reference skills for this role: {json.dumps(required_skills)}
- CGPA: {student['cgpa']} / 10
- Aptitude score: {student['aptitude_score']} / 100
- Coding score: {student['coding_score']} / 100
- Calculated readiness score: {score} / 100
- Reference skill coverage: {coverage}%

Rules:
1. Identify missing skills by comparing current skills against the reference skills.
2. Only list skills from the reference list as missing. If the reference list is empty,
   infer a small set of sensible role skills and clearly use them as suggestions.
3. Write a short, encouraging readiness_report of no more than 120 words.
4. Give exactly 3 learning_path items, in a sensible beginner-to-advanced order.
5. Each learning_path item must contain step (1, 2, or 3), skill, and resource_type.
6. resource_type must be one of: Online course, Hands-on project, Documentation,
   Video tutorial, Practice exercises, Certification, Workshop.
7. Return ONLY valid JSON. Do not use Markdown fences.

Required JSON shape:
{{
  "missing_skills": ["skill 1", "skill 2"],
  "readiness_report": "A report of at most 120 words.",
  "learning_path": [
    {{"step": 1, "skill": "skill name", "resource_type": "Online course"}},
    {{"step": 2, "skill": "skill name", "resource_type": "Hands-on project"}},
    {{"step": 3, "skill": "skill name", "resource_type": "Practice exercises"}}
  ]
}}
"""

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "Return accurate, concise career analysis as valid JSON only.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
        max_tokens=900,
        response_format={"type": "json_object"},
    )

    raw = response.choices[0].message.content
    result = extract_json(raw)

    missing = result.get("missing_skills", [])
    report = str(result.get("readiness_report", "")).strip()
    path = result.get("learning_path", [])

    if not isinstance(missing, list):
        raise ValueError("AI returned an invalid missing_skills field.")
    if not isinstance(path, list) or len(path) != 3:
        raise ValueError("AI must return exactly 3 learning path steps.")

    # Enforce the 120-word limit in the application as well.
    report_words = report.split()
    report = " ".join(report_words[:120])

    cleaned_path = []
    for index, item in enumerate(path, start=1):
        if not isinstance(item, dict):
            raise ValueError("AI returned an invalid learning path item.")
        resource = str(item.get("resource_type", "Online course"))
        if resource not in RESOURCE_TYPES:
            resource = "Online course"
        cleaned_path.append({
            "step": index,
            "skill": str(item.get("skill", "Skill development")),
            "resource_type": resource,
        })

    return {
        "missing_skills": [str(skill) for skill in missing],
        "readiness_report": report,
        "learning_path": cleaned_path,
        "analysis_source": f"Groq AI ({model})",
    }


def load_dataset():
    """Load CSV beside app.py, or allow the user to upload it."""
    app_dir = Path(__file__).resolve().parent
    candidates = [
        app_dir / "student_skills.csv",
        Path.cwd() / "student_skills.csv",
    ]

    for file_path in candidates:
        if file_path.exists():
            return pd.read_csv(file_path), str(file_path)

    uploaded = st.file_uploader("Upload student_skills.csv", type=["csv"])
    if uploaded is not None:
        return pd.read_csv(uploaded), uploaded.name

    return None, None


def validate_dataset(df):
    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(
            "CSV is missing required columns: " + ", ".join(missing_columns)
        )

    df = df.copy()
    for col in ["cgpa", "aptitude_score", "coding_score"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=[
        "student_id", "branch", "cgpa", "aptitude_score",
        "coding_score", "target_role",
    ])

    df["skills"] = df["skills"].fillna("").astype(str)
    df["student_id"] = df["student_id"].astype(str)
    df["target_role"] = df["target_role"].astype(str)
    df["branch"] = df["branch"].astype(str)

    if df.empty:
        raise ValueError("The CSV has no valid student rows.")

    return df


def analyze_all_students(df, api_key, model, use_groq):
    """Analyze the batch and cache results in Streamlit session state."""
    results = []
    progress = st.progress(0, text="Preparing student analysis...")

    for index, (_, student) in enumerate(df.iterrows(), start=1):
        student_id = str(student["student_id"])
        cache_key = f"{student_id}_{student['target_role']}_{student['skills']}"

        cached = st.session_state.analysis_cache.get(cache_key)
        if cached is not None:
            analysis = cached
        else:
            if use_groq and api_key:
                try:
                    analysis = groq_analysis(student, api_key, model)
                except Exception as exc:
                    st.warning(
                        f"Groq analysis failed for {student_id}; "
                        f"using local analysis. Details: {exc}"
                    )
                    analysis = local_analysis(student)
            else:
                analysis = local_analysis(student)

            st.session_state.analysis_cache[cache_key] = analysis

        score, coverage = calculate_readiness(student)
        results.append({
            "student_id": student_id,
            "branch": student["branch"],
            "cgpa": float(student["cgpa"]),
            "aptitude_score": int(student["aptitude_score"]),
            "coding_score": int(student["coding_score"]),
            "target_role": student["target_role"],
            "readiness_score": score,
            "skill_coverage_percent": coverage,
            "missing_skills": "; ".join(analysis["missing_skills"]),
            "readiness_report": analysis["readiness_report"],
            "learning_path_json": json.dumps(
                analysis["learning_path"], ensure_ascii=False
            ),
            "analysis_source": analysis["analysis_source"],
        })

        progress.progress(
            index / len(df),
            text=f"Analyzed {index} of {len(df)} students...",
        )

    progress.empty()
    return pd.DataFrame(results)


# ------------------------------ UI ------------------------------

st.title("🎓 Student Career Readiness Analyzer")
st.caption(
    "Analyze role-specific skill gaps, generate learning plans, "
    "and compare student readiness."
)

with st.sidebar:
    st.header("⚙️ AI Settings")
    api_key = st.text_input(
        "Groq API key",
        type="password",
        value=os.getenv("GROQ_API_KEY", ""),
        help="You can also set the GROQ_API_KEY environment variable.",
    )
    model = st.text_input(
        "Groq model",
        value=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        help="Change this if your Groq account uses a different available model.",
    )
    use_groq = st.checkbox(
        "Use Groq AI",
        value=True,
        help="If disabled or no API key is provided, the app uses local role-skill rules.",
    )
    st.divider()
    st.caption("Readiness score formula")
    st.write("CGPA: 20%")
    st.write("Aptitude: 25%")
    st.write("Coding: 30%")
    st.write("Role skill coverage: 25%")

df, dataset_source = load_dataset()

if df is None:
    st.info(
        "Place **student_skills.csv** in the same folder as app.py, "
        "or upload it above to continue."
    )
    st.stop()

try:
    df = validate_dataset(df)
except Exception as error:
    st.error(str(error))
    st.stop()

st.success(f"Loaded {len(df)} student records from {dataset_source}.")

if "analysis_cache" not in st.session_state:
    st.session_state.analysis_cache = {}
if "batch_results" not in st.session_state:
    st.session_state.batch_results = None

with st.expander("Preview student dataset", expanded=False):
    st.dataframe(df, use_container_width=True, hide_index=True)

top_left, top_right = st.columns([3, 1])
with top_left:
    st.subheader("Batch analysis")
    st.write(
        "Run the analysis to calculate readiness scores and generate "
        "skill-gap reports for all students."
    )
with top_right:
    if st.button("🚀 Analyze all students", type="primary", use_container_width=True):
        if use_groq and not api_key:
            st.warning(
                "No Groq API key was provided. The app will use its local "
                "role-skill analysis. Add a Groq key in the sidebar for AI reports."
            )
        with st.spinner("Analyzing the student batch..."):
            st.session_state.batch_results = analyze_all_students(
                df, api_key, model, use_groq and bool(api_key)
            )
        st.success("Batch analysis completed!")

results_df = st.session_state.batch_results

if results_df is None:
    st.info("Click **Analyze all students** to generate the leaderboard and reports.")
    st.stop()

# ------------------------------ Dashboard ------------------------------

st.divider()
st.subheader("📊 Batch overview")

average_score = results_df["readiness_score"].mean()
high_ready = int((results_df["readiness_score"] >= 80).sum())
needs_development = int((results_df["readiness_score"] < 60).sum())

metric1, metric2, metric3, metric4 = st.columns(4)
metric1.metric("Students analyzed", len(results_df))
metric2.metric("Average readiness", f"{average_score:.1f}/100")
metric3.metric("High readiness (80+)", high_ready)
metric4.metric("Needs development (<60)", needs_development)

# ------------------------------ Leaderboard ------------------------------

st.divider()
st.subheader("🏆 Readiness leaderboard")

leaderboard = results_df.sort_values(
    "readiness_score", ascending=False
).reset_index(drop=True)
leaderboard.insert(0, "rank", range(1, len(leaderboard) + 1))

st.dataframe(
    leaderboard[
        [
            "rank", "student_id", "branch", "target_role",
            "readiness_score", "skill_coverage_percent",
        ]
    ],
    use_container_width=True,
    hide_index=True,
)

st.bar_chart(
    leaderboard.set_index("student_id")["readiness_score"].head(15),
    y_label="Readiness score",
)

# ------------------------------ Individual report ------------------------------

st.divider()
st.subheader("👤 Individual student report")

student_ids = results_df["student_id"].tolist()
selected_id = st.selectbox("Select a student", student_ids)

selected_result = results_df[
    results_df["student_id"] == selected_id
].iloc[0]
selected_student = df[df["student_id"] == selected_id].iloc[0]

col1, col2, col3 = st.columns(3)
col1.metric("Readiness score", f"{selected_result['readiness_score']}/100")
col2.metric("Skill coverage", f"{selected_result['skill_coverage_percent']}%")
col3.metric("Target role", selected_result["target_role"])

st.write(f"**Branch:** {selected_result['branch']}  |  **CGPA:** {selected_result['cgpa']}")
st.write(f"**Current skills:** {selected_student['skills']}")

missing_skills = [
    skill.strip()
    for skill in str(selected_result["missing_skills"]).split(";")
    if skill.strip()
]

st.markdown("#### Skills to develop")
if missing_skills:
    st.write(", ".join(missing_skills))
else:
    st.success("No missing skills found in the role reference list.")

st.markdown("#### Encouraging readiness report")
st.info(selected_result["readiness_report"])
st.caption(
    f"Report source: {selected_result['analysis_source']} "
    f"· {len(selected_result['readiness_report'].split())} words"
)

st.markdown("#### 3-step learning path (JSON)")
try:
    learning_path = json.loads(selected_result["learning_path_json"])
except (TypeError, json.JSONDecodeError):
    learning_path = []

st.code(
    json.dumps(learning_path, indent=2, ensure_ascii=False),
    language="json",
)

# ------------------------------ CSV export ------------------------------

st.divider()
st.subheader("📥 Export batch summary")

export_columns = [
    "student_id",
    "branch",
    "cgpa",
    "aptitude_score",
    "coding_score",
    "target_role",
    "readiness_score",
    "skill_coverage_percent",
    "missing_skills",
    "readiness_report",
    "learning_path_json",
    "analysis_source",
]

csv_data = results_df[export_columns].to_csv(index=False).encode("utf-8-sig")

st.download_button(
    label="⬇️ Download batch summary as CSV",
    data=csv_data,
    file_name="student_readiness_summary.csv",
    mime="text/csv",
    type="primary",
)

st.caption(
    "Readiness scores are an indicative learning aid, not a hiring decision. "
    "Groq reports require a valid API key and internet access."
)
