import streamlit as st
import joblib
import pandas as pd
import re
import PyPDF2
import docx
import io
import time
import urllib.parse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- Session State Initialization ---
if 'saved_jobs' not in st.session_state: st.session_state.saved_jobs = set()
if 'chat_history' not in st.session_state: 
    st.session_state.chat_history = [{"role": "assistant", "content": "👋 Welcome! I'm your Career Coach. Ask me how to improve your ATS score, what skills to learn next, or for interview prep advice!"}]
if 'core_data' not in st.session_state: st.session_state.core_data = None

# --- Configuration & Styling ---
st.set_page_config(page_title="Career Intelligence Platform", page_icon="🚀", layout="wide")

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    .stApp { background-color: #0B0F19; color: #E2E8F0; }
    
    /* Premium Glassmorphism Cards */
    .glass-card {
        background: linear-gradient(145deg, rgba(30, 41, 59, 0.7) 0%, rgba(15, 23, 42, 0.7) 100%);
        backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 16px; 
        padding: 24px; 
        margin-bottom: 24px;
        box-shadow: 0 10px 30px -10px rgba(0, 0, 0, 0.5);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .glass-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 40px -10px rgba(99, 102, 241, 0.2);
        border: 1px solid rgba(99, 102, 241, 0.2);
    }
    
    /* Headers & Text */
    .gradient-text {
        background: linear-gradient(to right, #8B5CF6, #3B82F6, #14B8A6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
    }
    .card-title {
        color: #94A3B8; font-size: 0.95rem; font-weight: 600; text-transform: uppercase; letter-spacing: 1px;
        margin-bottom: 15px; display: flex; align-items: center; gap: 8px;
    }
    
    /* Skill Tags */
    .skill-container { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px;}
    .skill-tag {
        background: rgba(59, 130, 246, 0.1); border: 1px solid rgba(59, 130, 246, 0.3);
        color: #60A5FA; padding: 6px 12px; border-radius: 8px; font-size: 0.85rem; font-weight: 600;
        transition: all 0.2s;
    }
    .skill-tag:hover { background: rgba(59, 130, 246, 0.2); transform: scale(1.05); }
    .skill-tag.missing {
        background: rgba(239, 68, 68, 0.1); border: 1px solid rgba(239, 68, 68, 0.3); color: #F87171;
    }
    
    /* Big Metrics */
    .metric-val { font-size: 3rem; font-weight: 800; line-height: 1; margin: 10px 0; }
    .clr-exc { color: #10B981; text-shadow: 0 0 20px rgba(16, 185, 129, 0.3); } 
    .clr-good { color: #F59E0B; text-shadow: 0 0 20px rgba(245, 158, 11, 0.3); } 
    .clr-poor { color: #EF4444; text-shadow: 0 0 20px rgba(239, 68, 68, 0.3); }
    
    /* Job Match Simulation */
    .app-high { border-left: 4px solid #10B981; background: rgba(16, 185, 129, 0.05); padding:16px; margin-bottom:12px; border-radius:8px;}
    .app-med { border-left: 4px solid #F59E0B; background: rgba(245, 158, 11, 0.05); padding:16px; margin-bottom:12px; border-radius:8px;}
    .app-low { border-left: 4px solid #EF4444; background: rgba(239, 68, 68, 0.05); padding:16px; margin-bottom:12px; border-radius:8px;}
    
    /* Buttons and Links */
    .link-btn { 
        text-decoration: none; padding: 6px 12px; border-radius: 6px; font-size: 0.8rem; font-weight: 600; 
        color: white !important; transition: opacity 0.2s; display: inline-block; text-align: center;
    }
    .link-btn:hover { opacity: 0.8; }
    
    /* Fix Streamlit Tab Styling Native */
    div[data-baseweb="tab-list"] { gap: 10px; }
    div[data-baseweb="tab"] { 
        background-color: rgba(30, 41, 59, 0.5) !important; border-radius: 8px !important; padding: 10px 20px !important; 
        border: 1px solid rgba(255,255,255,0.05) !important;
    }
    div[aria-selected="true"] { background-color: #3B82F6 !important; border: 1px solid #60A5FA !important; }
</style>
""", unsafe_allow_html=True)

# --- NLP Resources ---
SKILLS_DB = {
    "Python", "Java", "C++", "C#", "JavaScript", "React", "Angular", "Vue", "Node.js", "Ruby", "PHP", "Go", "Rust", "Swift", "Kotlin",
    "SQL", "NoSQL", "MongoDB", "PostgreSQL", "MySQL", "Oracle",
    "Machine Learning", "Deep Learning", "Data Science", "Artificial Intelligence", "NLP",
    "TensorFlow", "Keras", "PyTorch", "Scikit-Learn", "Pandas", "NumPy", "Matplotlib",
    "AWS", "Azure", "GCP", "Docker", "Kubernetes", "Jenkins", "CI/CD", "Git", "GitHub", "Linux",
    "HTML", "CSS", "TypeScript", "Django", "Flask", "Spring Boot",
    "Communication", "Leadership", "Teamwork", "Problem Solving", "Agile", "Scrum"
}

ACTION_VERBS = {
    "led", "managed", "developed", "engineered", "orchestrated", "architected", "designed",
    "implemented", "spearheaded", "optimized", "increased", "decreased", "delivered",
    "launched", "transformed", "streamlined", "synthesized", "resolved"
}

RECOMMENDATIONS_MAP = {
    "Data Science": {
        "roles": ["Data Scientist", "Machine Learning Engineer", "AI Researcher"], 
        "path": ["Data Analyst", "Data Scientist", "Lead ML Engineer"],
        "key_skills": {"Python", "SQL", "Machine Learning", "Pandas", "Scikit-Learn"}
    },
    "Software Engineering": {
        "roles": ["Software Engineer", "Backend Developer", "Systems Architect"], 
        "path": ["Junior Developer", "Software Engineer", "Systems Architect"],
        "key_skills": {"Java", "Python", "Git", "Docker", "CI/CD"}
    },
    "Web Designing": {
        "roles": ["UI/UX Designer", "Frontend Developer", "Product Designer"], 
        "path": ["Junior Designer", "Frontend Developer", "Creative Director"],
        "key_skills": {"HTML", "CSS", "JavaScript", "React"}
    },
    "Java Developer": {
        "roles": ["Java Backend Engineer", "Enterprise Architect", "Android Developer"], 
        "path": ["Junior Java Developer", "Senior Java Engineer", "Enterprise Architect"],
        "key_skills": {"Java", "Spring Boot", "SQL", "Git"}
    },
    "HR": {
        "roles": ["Talent Acquisition", "HR Manager", "People Ops"], 
        "path": ["HR Coordinator", "HR Manager", "VP of People"],
        "key_skills": {"Communication", "Leadership", "Problem Solving", "Excel"}
    },
    "Default": {
        "roles": ["Business Analyst", "Project Manager", "Product Manager"], 
        "path": ["Analyst", "Manager", "Director"],
        "key_skills": {"Communication", "Problem Solving", "Agile", "Leadership"}
    }
}

# --- Core Logic Engine ---
@st.cache_resource
def load_model():
    try: return joblib.load("resume_classifier.pkl")
    except: return None

def extract_text(file):
    try:
        if file.name.endswith(".pdf"):
            pdf = PyPDF2.PdfReader(io.BytesIO(file.read()))
            return "\n".join([p.extract_text() for p in pdf.pages if p.extract_text()])
        elif file.name.endswith(".docx"):
            doc = docx.Document(io.BytesIO(file.read()))
            return "\n".join([p.text for p in doc.paragraphs])
    except: pass
    return ""

def generate_ai_chat_response(prompt, data):
    prompt_l = prompt.lower()
    if not data: return "Please analyze your resume first before we begin coaching!"
    
    if "improve" in prompt_l or "weakness" in prompt_l:
        if data['weaknesses']: return f"I noticed a few flaws in your profile. Specifically: '{data['weaknesses'][0]['s']}' Fixing this will organically raise your ATS compatibility from {data['ats']}!"
        return "Your resume structure already looks excellent! To improve further, ensure all your bullet points use the STAR (Situation, Task, Action, Result) format."
    elif "job" in prompt_l or "role" in prompt_l:
        return f"Based on your classification as a **{data['category']}**, I strongly advise searching for roles like **{data['roles'][0]}**. You currently possess {len(data['skills'])} relevant baseline skills for this!"
    elif "skill" in prompt_l or "learn" in prompt_l:
        if data['missing']: return f"To hit the baseline for {data['category']} positions, prioritize learning: **{', '.join(list(data['missing'])[:3])}**."
        return "You have incredible baseline metrics! Consider exploring advanced System Design or Cloud Architectural patterns next."
    return f"Great question! Navigating the {data['category']} landscape can be tough. Keep your ATS score above {data['ats']} and focus on networking."

def process_resume(text, model, jd_text=""):
    clean_text = " ".join(text.split())
    words = len(clean_text.split())
    text_lower = clean_text.lower()
    
    # Classification
    category, confidence = "Software Engineering", 85.5
    if model is not None:
        try:
            pred = model.predict([clean_text])
            category = str(pred[0])
            if hasattr(model, "predict_proba"):
                confidence = round(max(model.predict_proba([clean_text])[0]) * 100, 1)
        except: pass
    else:
        if "data" in text_lower or "machine learning" in text_lower: category, confidence = "Data Science", 94.2
        elif "java" in text_lower: category, confidence = "Java Developer", 88.5

    # Extraction
    skills = sorted([s for s in SKILLS_DB if (s.lower() in text_lower if not s.isalnum() else re.search(rf'\b{re.escape(s.lower())}\b', text_lower))])
    metrics = re.findall(r'\d+%|\$\d+|\d+\s*(?:users|clients|revenue|increase|decrease|hours|months)', text_lower)

    # ATS & Weaknesses
    s_len = 30 if 300 <= words <= 1200 else 15
    s_skills = 40 if len(skills) >= 10 else 25 if len(skills) >= 5 else 10
    
    weaknesses = []
    if words < 200: weaknesses.append({"i": "Too Short", "s": "Not enough detail for ATS to parse accurately."})
    elif words > 1200: weaknesses.append({"i": "Too Long", "s": "ATS might truncate processing. Keep it concise."})
    if not metrics: weaknesses.append({"i": "Low Quantifiable Impact", "s": "Include more numbers (% or $) to pass strategic filters."})
    if not all(h in text_lower for h in ['experience', 'education']): weaknesses.append({"i": "Missing Headers", "s": "Ensure Experience and Education are clearly labeled."})
    
    s_impact = 30 - (len(weaknesses) * 5)
    ats_total = max(0, min(100, s_len + s_skills + s_impact))

    # JD Matching
    jd_match = 0.0
    if jd_text.strip():
        try:
            vec = TfidfVectorizer(stop_words='english')
            mat = vec.fit_transform([clean_text, " ".join(jd_text.split())])
            jd_match = round(cosine_similarity(mat[0:1], mat[1:2])[0][0] * 100, 1)
        except: pass

    # Readiness
    if len(skills) >= 12 and ats_total >= 80: readiness = "Advanced"
    elif len(skills) >= 5 and ats_total >= 50: readiness = "Intermediate"
    else: readiness = "Beginner"

    bp = RECOMMENDATIONS_MAP.get(category, RECOMMENDATIONS_MAP["Default"])
    
    return {
        "category": category, "confidence": confidence, "skills": skills, "words": words,
        "ats": ats_total, "ats_b": {"l": s_len, "s": s_skills, "i": s_impact},
        "weaknesses": weaknesses, "jd_match": jd_match, "readiness": readiness, 
        "roles": bp["roles"], "path": bp["path"], "missing": bp["key_skills"].difference(set(skills)), "key_skills": bp["key_skills"]
    }

# --- Action Hooks ---
def save_job_trigger(job_title):
    st.session_state.saved_jobs.add(job_title)

def remove_job_trigger(job_title):
    st.session_state.saved_jobs.discard(job_title)

# --- UI Rendering Helpers ---
def render_progress(val, max_val=100):
    pct = (val / max_val) * 100
    color = "#10B981" if pct >= 70 else "#F59E0B" if pct >= 40 else "#EF4444"
    return f'<div style="width:100%; background:rgba(255,255,255,0.05); border-radius:10px; height:8px; margin-top:8px;"><div style="width:{pct}%; background:{color}; height:100%; border-radius:10px; transition:width 1s ease;"></div></div>'

# --- Main App ---
def main():
    st.markdown("<h1 style='text-align: center;'><span class='gradient-text'>Career Intelligence Engine</span></h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #94A3B8; margin-bottom: 40px;'>Empowering your career journey through deep AI metrics and tailored navigation.</p>", unsafe_allow_html=True)

    model = load_model()

    # --- INPUT LAYER (Streamlined) ---
    with st.sidebar:
        st.markdown("<h2 style='color:#E2E8F0;'>📁 Upload Center</h2>", unsafe_allow_html=True)
        st.markdown("<p style='color:#94A3B8; font-size:0.9rem;'>Initialize the engine by providing your profile.</p>", unsafe_allow_html=True)
        
        res_file = st.file_uploader("Upload Resume (.pdf / .docx)", type=["pdf", "docx"], label_visibility="collapsed")
        with st.expander("Or Paste Raw Text", expanded=False):
            res_ta = st.text_area("Resume Text:", height=150, label_visibility="collapsed")
        
        st.markdown("<br>", unsafe_allow_html=True)
        jd_text = st.text_area("Target Job Listing (Optional)", height=150, placeholder="Populate to unlock Semantic Match Simulator...")

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🚀 Analyze Profile", type="primary", use_container_width=True):
            raw = extract_text(res_file) if res_file else res_ta
            if raw.strip():
                with st.spinner("Compiling semantic vectors..."):
                    time.sleep(1) # Dramatic effect for presentation
                    st.session_state.core_data = process_resume(raw, model, jd_text)
            else:
                st.error("Please supply Resume data to proceed.")
                
        st.markdown("<hr style='border-color: rgba(255,255,255,0.05);'>", unsafe_allow_html=True)
        st.markdown("<div style='text-align:center; color:#64748B; font-size:0.8rem;'>Career Intelligence Engine v2.0</div>", unsafe_allow_html=True)

    # --- DASHBOARD RENDER ---
    if st.session_state.core_data is not None:
        data = st.session_state.core_data
        
        # Premium Tab Strip
        t1, t2, t3, t4 = st.tabs(["📊 Profile Analytics", "🚀 Job Radar", "📈 Optimization", "💬 AI Career Coach"])

        # TAB 1: Core Analytics (Highly Visual)
        with t1:
            st.markdown("<br>", unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3)
            
            with c1:
                st.markdown(f"""
                <div class='glass-card' style='text-align:center;'>
                    <div class='card-title' style='justify-content:center;'>📂 Classification</div>
                    <div style='color: #60A5FA; font-size: 1.8rem; font-weight:800; margin:15px 0;'>{data['category']}</div>
                    <div style='color:#94A3B8; font-size:0.9rem;'>Confidence: <span style='color:#10B981;'>{data['confidence']}%</span></div>
                </div>
                """, unsafe_allow_html=True)
            with c2:
                rdc = "clr-exc" if data['readiness'] == 'Advanced' else "clr-good" if data['readiness'] == 'Intermediate' else "clr-poor"
                st.markdown(f"""
                <div class='glass-card' style='text-align:center;'>
                    <div class='card-title' style='justify-content:center;'>⚔️ Readiness Status</div>
                    <div class='metric-val {rdc}' style='font-size: 2.2rem;'>{data['readiness']}</div>
                    <div style='color:#94A3B8; font-size:0.9rem;'>Derived from skill density</div>
                </div>
                """, unsafe_allow_html=True)
            with c3:
                ats_c = "clr-exc" if data['ats'] >= 75 else "clr-good" if data['ats'] >= 50 else "clr-poor"
                st.markdown(f"""
                <div class='glass-card' style='text-align:center;'>
                    <div class='card-title' style='justify-content:center;'>🎯 ATS Score</div>
                    <div class='metric-val {ats_c}'>{data['ats']}</div>
                    {render_progress(data['ats'])}
                </div>
                """, unsafe_allow_html=True)

            # Interactive Skill Explorer
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            st.markdown("<div class='card-title'>🧠 Technical Capability Graph</div>", unsafe_allow_html=True)
            st.markdown("<p style='color:#94A3B8; margin-bottom:10px;'>Technologies and languages successfully parsed from your document:</p>", unsafe_allow_html=True)
            if data['skills']: 
                st.markdown("<div class='skill-container'>" + "".join([f"<div class='skill-tag'>{s}</div>" for s in data['skills']]) + "</div>", unsafe_allow_html=True)
            else: 
                st.info("No standard technologies recognized. Try formatting them explicitly.")
            st.markdown("</div>", unsafe_allow_html=True)

        # TAB 2: Job Radar & Simulator
        with t2:
            st.markdown("<br>", unsafe_allow_html=True)
            colD1, colD2 = st.columns([1.5, 1])
            
            with colD1:
                st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
                st.markdown("<div class='card-title'>🎯 Job Match Simulator</div>", unsafe_allow_html=True)
                if not jd_text.strip():
                    st.info("Tip: Paste a Job Description in the sidebar to unlock accurate semantic match scores.")
                    roles = data['roles']
                else:
                    st.markdown(f"**Target Application Match:** <span style='color:#60A5FA; font-weight:800; font-size:1.4rem;'>{data['jd_match']}%</span>", unsafe_allow_html=True)
                    st.markdown(render_progress(data['jd_match']))
                    st.markdown("<br>", unsafe_allow_html=True)
                    roles = [data['roles'][0]]
                
                for r in roles:
                    m_score = data['jd_match'] if jd_text.strip() else 80
                    m_class = "app-high" if m_score >= 70 else "app-med" if m_score >= 40 else "app-low"
                    m_txt = "🟩 HIGH MATCH (Apply!)" if m_score >= 70 else "🟨 MED MATCH" if m_score >= 40 else "🟥 LOW MATCH"
                    
                    li = f"https://www.linkedin.com/jobs/search/?keywords={urllib.parse.quote(r)}"
                    ind = f"https://www.indeed.com/jobs?q={urllib.parse.quote_plus(r)}"
                    nau = f"https://www.naukri.com/{urllib.parse.quote(r).replace('%20', '-')}-jobs"
                    
                    st.markdown(f"<div class='{m_class}'>", unsafe_allow_html=True)
                    st.markdown(f"<div style='display:flex; justify-content:space-between; margin-bottom:12px;'><b>{r}</b> <span style='font-size:0.8rem; font-weight:bold; letter-spacing:1px;'>{m_txt}</span></div>", unsafe_allow_html=True)
                    
                    b_col1, b_col2 = st.columns([2.5, 1])
                    with b_col1:
                        st.markdown(f"""
                        <div style='display:flex; gap:8px;'>
                            <a href="{li}" target="_blank" class='link-btn' style='background:#0a66c2;'>LinkedIn</a>
                            <a href="{ind}" target="_blank" class='link-btn' style='background:#2164f3;'>Indeed</a>
                            <a href="{nau}" target="_blank" class='link-btn' style='background:#f16232;'>Naukri</a>
                        </div>
                        """, unsafe_allow_html=True)
                    with b_col2:
                        if r not in st.session_state.saved_jobs:
                            st.button("⭐ Save Role", key=f"s_{r}", on_click=save_job_trigger, args=(r,), use_container_width=True)
                        else:
                            st.button("✔️ Saved", key=f"s_{r}_d", disabled=True, use_container_width=True)
                    st.markdown("</div>", unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

            with colD2:
                # Saved Jobs Manager
                st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
                st.markdown("<div class='card-title'>📌 Pursuit Tracker</div>", unsafe_allow_html=True)
                if not st.session_state.saved_jobs:
                    st.markdown("<div style='text-align:center; padding:20px; color:#64748B;'>No saved jobs yet. Explore opportunities and save them here!</div>", unsafe_allow_html=True)
                else:
                    for s_job in list(st.session_state.saved_jobs): # Ensure iterate over list
                        st.markdown(f"""
                        <div style='background:rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.05); padding:12px; border-radius:8px; margin-bottom:10px;'>
                            <div style='font-weight:600; color:#E2E8F0; margin-bottom:8px;'>{s_job}</div>
                            <div style='display:flex; justify-content:space-between; align-items:center;'>
                                <span style='color:#F59E0B; font-size:0.75rem; font-weight:bold; background:rgba(245,158,11,0.1); padding:4px 8px; border-radius:4px;'>Pending Prep</span>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                        st.button("Remove", key=f"rm_{s_job}", on_click=remove_job_trigger, args=(s_job,))
                st.markdown("</div>", unsafe_allow_html=True)

        # TAB 3: Optimization & Insights
        with t3:
            st.markdown("<br>", unsafe_allow_html=True)
            colI1, colI2 = st.columns(2)
            with colI1:
                st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
                st.markdown("<div class='card-title'>🔍 Vulnerability Audit</div>", unsafe_allow_html=True)
                if not data['weaknesses']: st.success("Exceptional! No heuristic vulnerabilities flagged.")
                for w in data['weaknesses']:
                    st.markdown(f"""
                    <div style='border-left: 4px solid #EF4444; background: rgba(239, 68, 68, 0.05); padding: 16px; margin-bottom: 12px; border-radius: 8px;'>
                        <div style='color:#EF4444; font-weight:800; font-size:1.1rem; margin-bottom:4px;'>{w['i']}</div>
                        <div style='color:#94A3B8; font-size:0.95rem;'>{w['s']}</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                with st.expander("View Sub-ATS Breakdown"):
                    b_dat = data['ats_b']
                    st.markdown(f"**Structural:** {b_dat['l']}/30<br>**Skills:** {b_dat['s']}/40<br>**Penalties Avoided:** {b_dat['i']}/30", unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

            with colI2:
                st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
                st.markdown("<div class='card-title'>🧭 Career Upskilling Engine</div>", unsafe_allow_html=True)
                st.markdown("<p style='color:#94A3B8; margin-bottom:15px;'>Your AI-predicted optimal progression trajectory:</p>", unsafe_allow_html=True)
                
                # Custom progression visual
                st.markdown(f"""
                <div style='display:flex; justify-content:space-between; align-items:center; background:rgba(0,0,0,0.2); padding:20px; border-radius:12px; border:1px solid rgba(255,255,255,0.05);'>
                    <div style='text-align:center;'><div style='color:#94A3B8;font-size:0.8rem;text-transform:uppercase;'>Current</div><div style='font-weight:bold;color:#E2E8F0;margin-top:5px;'>{data['path'][0]}</div></div>
                    <div style='color:#3B82F6;'>▶</div>
                    <div style='text-align:center;'><div style='color:#94A3B8;font-size:0.8rem;text-transform:uppercase;'>Next Level</div><div style='font-weight:bold;color:#60A5FA;margin-top:5px;'>{data['path'][1]}</div></div>
                    <div style='color:#10B981;'>▶</div>
                    <div style='text-align:center;'><div style='color:#94A3B8;font-size:0.8rem;text-transform:uppercase;'>Target</div><div style='font-weight:bold;color:#34D399;margin-top:5px;'>{data['path'][2]}</div></div>
                </div>
                """, unsafe_allow_html=True)
                
                st.markdown("<br><p style='color:#EF4444; font-weight:600; margin-bottom:10px;'>Critical Skills Missing For Target Level:</p>", unsafe_allow_html=True)
                if data['missing']:
                    st.markdown("<div class='skill-container'>" + "".join([f"<div class='skill-tag missing'>{s}</div>" for s in data['missing']]) + "</div>", unsafe_allow_html=True)
                else: 
                    st.success("You possess all technical baseline skills! Focus on leadership and soft skills.")
                st.markdown("</div>", unsafe_allow_html=True)

        # TAB 4: Career Assistant
        with t4:
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("<div class='glass-card' style='display: flex; flex-direction: column;'>", unsafe_allow_html=True)
            st.markdown("<div class='card-title' style='margin-bottom: 20px;'>💬 AI Career Coach Simulator</div>", unsafe_allow_html=True)
            
            # Chat rendering container
            chat_container = st.container(height=350, border=False)
            with chat_container:
                for msg in st.session_state.chat_history:
                    with st.chat_message(msg["role"]):
                        st.markdown(msg["content"])
            
            # Use columns to align chat input neatly
            colIn1, colIn2 = st.columns([5, 1])
            prompt = st.chat_input("E.g., What skills should I learn? How do I raise my ATS?")
            if prompt:
                st.session_state.chat_history.append({"role": "user", "content": prompt})
                st.rerun()
            
            # Assistant Response Trigger
            if st.session_state.chat_history[-1]["role"] == "user":
                with st.spinner("AI is typing..."):
                    time.sleep(0.7)
                response = generate_ai_chat_response(st.session_state.chat_history[-1]["content"], data)
                st.session_state.chat_history.append({"role": "assistant", "content": response})
                st.rerun()

            st.markdown("</div>", unsafe_allow_html=True)
            
if __name__ == "__main__":
    main()
