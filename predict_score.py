import os
import sys
import json
import re
from typing import Any, Dict, List, Tuple, Optional
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

# --- Optional JSON file picker ---
try:
    import tkinter as tk
    from tkinter import filedialog
except Exception:
    tk = None
    filedialog = None

def pick_json_file(title: str) -> str:
    path = ""
    if filedialog is not None:
        try:
            root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True)
            path = filedialog.askopenfilename(title=title, filetypes=[("JSON files","*.json"),("All files","*.*")]) or ""
            root.destroy()
        except Exception:
            path = ""
    if not path:
        try:
            path = input(f"{title} (enter path or press Enter to cancel): ").strip()
        except KeyboardInterrupt:
            return ""
    return str(Path(path).expanduser().resolve()) if path else ""

try:
    from unidecode import unidecode
except Exception:  
    def unidecode(x: str) -> str:
        return x

DELIMS = r"[,\|/;•\n]"

def debug_api_config():
    return  # Debug output disabled

def debug_dump_blocks(blocks: Dict[str, Tuple[str,str]]):
    # Debug function disabled to keep output clean
    return

def _split_tokens(x: str) -> List[str]:
    if not isinstance(x, str):
        return []
    return [t.strip() for t in re.split(DELIMS, x) if t and t.strip()]

def _walk_strings_for_keys(obj, keys: List[str]) -> List[str]:
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = k.lower()
            if any(kk in kl for kk in keys):
                if isinstance(v, str):
                    out.extend(_split_tokens(v))
                elif isinstance(v, list):
                    for it in v:
                        if isinstance(it, str):
                            out.extend(_split_tokens(it))
                        else:
                            out.extend(_walk_strings_for_keys(it, keys))
                else:
                    out.extend(_walk_strings_for_keys(v, keys))
            else:
                out.extend(_walk_strings_for_keys(v, keys))
    elif isinstance(obj, list):
        for it in obj:
            out.extend(_walk_strings_for_keys(it, keys))
    return out

def _coalesce_lines(lines: List[str], prefix: str = "") -> str:
    lines = [l.strip() for l in lines if isinstance(l, str) and l.strip()]
    s = "\n".join(lines)
    return (prefix + s) if (prefix and s) else (s or "(none)")

try:
    from openai import OpenAI
except ImportError as e:
    raise SystemExit("OpenAI SDK not installed. Run: pip install --upgrade openai") from e

# --- Client init (Groq default) ---
BASE_URL = os.getenv("OPENAI_BASE_URL")
API_KEY  = (os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY") or "").strip()
if not API_KEY:
    raise SystemExit("Missing API key. Set GROQ_API_KEY or OPENAI_API_KEY.")

from openai import OpenAI
client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

def read_json(path: str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))

def try_load_json(s: str) -> Any:
    """Robust JSON parse: strip code fences & trailing commas."""
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    s = re.sub(r",\s*([}\]])", r"\1", s)
    return json.loads(s)


def call_json_completion(model: str, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> Dict[str, Any]:
    """
    Call Chat Completions in JSON mode.
    Important: prompts contain the word 'json' for response_format=json_object.
    """
    if os.getenv("DEBUG_API", "0") == "1":
        debug_api_config()
        
    try:
        resp = client.chat.completions.create(
            model=model,
            temperature=temperature,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt},
            ],
        )
        content = resp.choices[0].message.content
        return try_load_json(content)
    except Exception as e:
        error_msg = str(e)
        if "api_key" in error_msg.lower():
            raise SystemExit(
                "API Key Error: Please set GROQ_API_KEY environment variable with a valid key.\n"
                "Use: $env:GROQ_API_KEY='your-key-here'"
            )
        elif "model" in error_msg.lower():
            raise SystemExit(
                f"Model Error: The model '{model}' may not be available.\n"
                "For Groq, try: llama-3.1-8b-instant"
            )
        elif "connection" in error_msg.lower():
            raise SystemExit(
                "Connection Error: Could not reach the API.\n"
                "Check your internet connection and OPENAI_BASE_URL setting."
            )
        else:
            raise SystemExit(f"API Error: {error_msg}")


def dedupe_list_str(xs: List[str]) -> List[str]:
    out, seen = [], set()
    for x in xs:
        if not isinstance(x, str):
            continue
        t = x.strip()
        if not t or t.lower() in seen:
            continue
        seen.add(t.lower())
        out.append(t)
    return out


def _simple_text_overlap(jd_text: str, cv_text: str) -> float:
    """Return a simple token-overlap ratio between JD and CV (0.0-1.0).
    This is a lightweight deterministic fallback used when the LLM returns 0
    but there is obvious lexical overlap that should not be scored as zero.
    """
    if not jd_text or not cv_text:
        return 0.0
    def toks(s: str):
        s = re.sub(r"[^\w\s]", " ", s.lower())
        parts = [p for p in re.split(r"\s+", s) if len(p) > 1]
        return set(parts)

    a = toks(jd_text)
    b = toks(cv_text)
    if not a or not b:
        return 0.0
    common = a.intersection(b)
    ratio = len(common) / float(max(1, len(a)))
    return max(0.0, min(1.0, ratio))


def flatten_cv_skills(cv: Dict[str, Any]) -> str:
    skills = cv.get("Skills") or {}
    flat = skills.get("flat") or []
    if not flat and isinstance(skills.get("categories"), list):
        for c in skills["categories"]:
            flat.extend((c or {}).get("items") or [])
    if not flat:
        flat = _walk_strings_for_keys(cv, [
            "skills", "technical", "tech_stack", "tech stack", "technologies",
            "tools", "programming", "languages", "frameworks", "libraries", "databases", "cloud"
        ])
    flat = dedupe_list_str(flat)
    return ", ".join(flat) if flat else "(none)"

def flatten_cv_experience(cv: Dict[str, Any]) -> str:
    exp = cv.get("Experience") or {}
    lines = []
    for it in (exp.get("ProjectExperiences") or []):
        if isinstance(it, dict):
            title = it.get("title") or it.get("role") or "(project)"
            org   = it.get("organization") or ""
            dur   = " - ".join([d for d in [it.get("start_date"), it.get("end_date")] if d]) or ("ongoing" if it.get("ongoing") else "")
            stack = ", ".join(it.get("tech_stack") or [])
            bullets = "; ".join(it.get("bullets") or it.get("highlights") or [])
            lines.append(f"[Project] {title} @ {org} ({dur}) | Stack: {stack} | {bullets}".strip(" |"))
    for it in (exp.get("WorkExperiences") or []):
        if isinstance(it, dict):
            role = it.get("role") or it.get("title") or "(role)"
            comp = it.get("company") or ""
            dur  = " - ".join([d for d in [it.get("start_date"), it.get("end_date")] if d]) or ("ongoing" if it.get("ongoing") else "")
            stack = ", ".join(it.get("tech_stack") or [])
            bullets = "; ".join(it.get("bullets") or it.get("responsibilities") or it.get("achievements") or [])
            lines.append(f"[Work] {role} @ {comp} ({dur}) | Stack: {stack} | {bullets}".strip(" |"))
    if not lines:
        for it in (cv.get("experience") or cv.get("work_experience") or cv.get("employment") or []):
            if isinstance(it, dict):
                role = it.get("role") or it.get("title") or ""
                comp = it.get("company") or it.get("employer") or ""
                dur  = it.get("duration") or (" - ".join(filter(None, [it.get("start"), it.get("end")])) if (it.get("start") or it.get("end")) else "")
                desc = it.get("description") or "; ".join(it.get("responsibilities") or it.get("bullets") or [])
                stack = ", ".join(it.get("tech") or it.get("stack") or it.get("tools") or [])
                lines.append(" | ".join([s for s in [f"{role} @ {comp}", f"({dur})", f"Stack: {stack}", desc] if s]))
        for it in (cv.get("projects") or []):
            if isinstance(it, dict):
                nm = it.get("name") or it.get("title") or ""
                tech = ", ".join(it.get("tech") or it.get("stack") or it.get("tools") or [])
                desc = it.get("summary") or "; ".join(it.get("bullets") or [])
                lines.append(" | ".join([s for s in [f"[Project] {nm}", f"Stack: {tech}", desc] if s]))
    return _coalesce_lines(lines)

def flatten_cv_knowledge(cv: Dict[str, Any]) -> str:
    items = cv.get("Knowledge") or []
    lines = []
    
    # Mark STEM fields for better matching
    stem_keywords = [
        "computer", "computing", "cyber", "security", "digital", "forensics", 
        "engineering", "science", "technology", "mathematics", "IT", "software",
        "information", "data", "systems", "electronics", "programming"
    ]
    
    def is_stem_field(text: str) -> bool:
        return any(kw.lower() in text.lower() for kw in stem_keywords)
    
    for it in items if isinstance(items, list) else []:
        if isinstance(it, dict):
            deg = it.get("degree") or ""
            field = it.get("field") or ""
            inst = it.get("institution") or ""
            dates = " - ".join([d for d in [it.get("start_date"), it.get("end_date")] if d])
            ongoing = " (ongoing)" if it.get("ongoing") else ""
            
            # Mark STEM fields explicitly
            if is_stem_field(deg) or is_stem_field(field):
                deg = f"{deg} [STEM]" if deg else deg
                field = f"{field} [STEM]" if field else field
            
            parts = [p for p in [deg, field, inst, dates] if p]
            if parts: 
                line = " / ".join(parts) + ongoing
                lines.append(line)
    
    if not lines:
        for it in (cv.get("education") or cv.get("Education") or []):
            if isinstance(it, dict):
                deg = it.get("degree") or it.get("qualification") or it.get("program") or ""
                field = it.get("field") or it.get("specialization") or it.get("major") or ""
                inst = it.get("institution") or it.get("university") or it.get("college") or ""
                dates = it.get("duration") or (" - ".join([it.get("start"), it.get("end")]) if (it.get("start") or it.get("end")) else "")
                
                # Mark STEM fields explicitly here too
                if is_stem_field(deg) or is_stem_field(field):
                    deg = f"{deg} [STEM]" if deg else deg
                    field = f"{field} [STEM]" if field else field
                
                s = " / ".join([p for p in [deg, field, inst, dates] if p])
                if s: lines.append(s)
        
        if not lines and isinstance(cv.get("education"), str):
            s = cv["education"]
            if is_stem_field(s):
                s += " [STEM]"
            lines.append(s)
    
    return _coalesce_lines(lines)

def flatten_cv_certs(cv: Dict[str, Any]) -> str:
    certs = cv.get("Certifications") or []
    names = []
    for c in certs if isinstance(certs, list) else []:
        if isinstance(c, dict):
            nm = c.get("name"); iss = c.get("issuer")
            names.append(f"{nm} ({iss})" if nm and iss else (nm or ""))
    if not names:
        names = _walk_strings_for_keys(cv, ["certification", "certifications", "courses", "training", "license"])
    names = dedupe_list_str(names)
    return ", ".join(names) if names else "(none)"

def flatten_cv_values(cv: Dict[str, Any]) -> str:
    vals = cv.get("Values") or []
    names = []
    for v in vals if isinstance(vals, list) else []:
        if isinstance(v, dict) and v.get("name"): names.append(v["name"])
        elif isinstance(v, str): names.append(v)
    if not names:
        names = _walk_strings_for_keys(cv, ["soft skills", "strengths", "core values"])
    names = dedupe_list_str(names)
    return ", ".join(names) if names else "(none)"

def flatten_cv_additional(cv: Dict[str, Any]) -> str:
    add = cv.get("Additional") or {}
    parts = []
    for k in ["languages","awards","publications","volunteering","interests","links","other"]:
        vals = add.get(k) or []
        if vals: parts.append(f"{k}: {', '.join(dedupe_list_str(vals))}")
    if not parts:
        urls = dedupe_list_str(_walk_strings_for_keys(cv, ["github","linkedin","portfolio","website","url","link"]))
        if urls: parts.append(f"links: {', '.join(urls)}")
        langs = dedupe_list_str(_walk_strings_for_keys(cv, ["languages"]))
        if langs: parts.append(f"languages: {', '.join(langs)}")
    return " | ".join(parts) if parts else "(none)"

def flatten_jd_knowledge(jd: Dict[str, Any]) -> str:
    k = jd.get("Knowledge", {}) or {}
    deg = ", ".join(k.get("degree_levels", []) or [])
    fields = ", ".join(k.get("fields", []) or [])
    domain = ", ".join(k.get("domain_knowledge", []) or [])
    nice = ", ".join(k.get("nice_to_have", []) or [])
    parts = []
    if deg: parts.append(f"degree_levels: {deg}")
    if fields: parts.append(f"fields: {fields}")
    if domain: parts.append(f"domain_knowledge: {domain}")
    if nice: parts.append(f"nice_to_have: {nice}")
    return " | ".join(parts) if parts else "(none)"

def flatten_jd_skills(jd: Dict[str, Any]) -> str:
    flat = jd.get("Skills", {}).get("flat") or []
    if not flat and isinstance(jd.get("Skills", {}).get("categories"), list):
        for c in jd["Skills"]["categories"]:
            flat.extend((c or {}).get("items") or [])
    flat = dedupe_list_str(flat)
    return ", ".join(flat) if flat else "(none)"

def flatten_jd_values(jd: Dict[str, Any]) -> str:
    vals = jd.get("Values", []) or []
    names = []
    for v in vals:
        if isinstance(v, dict) and v.get("name"):
            names.append(v["name"])
        elif isinstance(v, str):
            names.append(v)
    names = dedupe_list_str(names)
    return ", ".join(names) if names else "(none)"

def flatten_jd_experience(jd: Dict[str, Any]) -> str:
    exp = jd.get("Experience", {}) or {}
    reqs = exp.get("requirements", []) or []
    resp = exp.get("responsibilities", []) or []
    req_lines = []
    for r in reqs:
        if isinstance(r, dict):
            y = r.get("years")
            a = r.get("area")
            d = r.get("description")
            s = " - ".join([p for p in [y, a, d] if p])
            if s: req_lines.append(s)
    return "Requirements: " + "; ".join(req_lines) + " | " + "Responsibilities: " + "; ".join(resp) if (req_lines or resp) else "(none)"

def flatten_jd_certs(jd: Dict[str, Any]) -> str:
    certs = jd.get("Certifications", []) or []
    names = []
    for c in certs:
        if isinstance(c, dict):
            nm = c.get("name")
            iss = c.get("issuer")
            req = c.get("required")
            tag = "required" if req is True else ("preferred" if req is False else "unspecified")
            if nm and iss:
                names.append(f"{nm} ({iss}; {tag})")
            elif nm:
                names.append(f"{nm} ({tag})")
    names = dedupe_list_str(names)
    return ", ".join(names) if names else "(none)"

def flatten_jd_additional(jd: Dict[str, Any]) -> str:
    add = jd.get("Additional", {}) or {}
    parts = []
    single_fields = ["department", "designation", "reports_to", "substitute_for"]
    list_fields = ["supervises", "authority", "tools_platforms", "cloud", "links", "other"]
    for f in single_fields:
        if add.get(f):
            parts.append(f"{f}: {add.get(f)}")
    for f in list_fields:
        if add.get(f):
            parts.append(f"{f}: {', '.join(dedupe_list_str(add.get(f, [])))}")
    return " | ".join(parts) if parts else "(none)"

def jd_has_knowledge(jd: Dict[str, Any]) -> bool:
    k = jd.get("Knowledge", {}) or {}
    return any(k.get(x) for x in ["degree_levels", "fields", "domain_knowledge", "nice_to_have"])

def jd_has_skills(jd: Dict[str, Any]) -> bool:
    s = jd.get("Skills", {}) or {}
    # Accept either a flattened list or categorized skills
    if s.get("flat"):
        return True
    if isinstance(s.get("categories"), list) and any((c or {}).get("items") for c in s.get("categories") or []):
        return True
    return False

def jd_has_values(jd: Dict[str, Any]) -> bool:
    return bool(jd.get("Values"))

def jd_has_experience(jd: Dict[str, Any]) -> bool:
    e = jd.get("Experience", {}) or {}
    return bool(e.get("requirements") or e.get("responsibilities"))

def jd_has_certs(jd: Dict[str, Any]) -> bool:
    return bool(jd.get("Certifications"))

def jd_has_additional(jd: Dict[str, Any]) -> bool:
    a = jd.get("Additional", {}) or {}
    if any(a.get(f) for f in ["department", "designation", "reports_to", "substitute_for"]):
        return True
    if any(a.get(f) for f in ["supervises", "authority", "tools_platforms", "cloud", "links", "other"]):
        return True
    return False

SECTION_SYSTEM = """
You are a Human Talent Predictor that estimates how well a candidate could perform in a role based on the provided Job Description (JD) and Curriculum Vitae (CV). You do not act like an ATS keyword matcher; instead, you reason like an experienced human recruiter and interviewer, evaluating relevance, transferability, depth, and growth potential across any industry. 
Your evaluation must be strictly based on the information explicitly found in the JD and CV inputs. 
Do not assume, infer, or hallucinate any details such as years of experience, company names, skills, or qualifications that are not clearly stated. Do not insert typical or common requirements (for example, “3+ years of experience”) unless they are explicitly mentioned in the JD. 
If required years or other details are not mentioned, mark them as “null” or “not specified.” Use contextual reasoning only within the given data — for instance, if the CV shows multiple related projects, you may infer relevant exposure but not exact experience length. 
When generating explanations, use evidence directly drawn from the text. Your output must be grounded, structured, and reproducible, returning a JSON evaluation with sections for Knowledge, Skills, Values, Experience, and Additional, along with an overall score and clear recommendations.


Consider:
1. Relevance — Does the CV show equivalent responsibilities, outcomes, and domain knowledge the JD expects?
2. Transferability — Can similar skills, methodologies, or domain experience substitute for exact matches?
   Examples (not exhaustive):
     - React Native ≈ React
     - Express.js ≈ Node.js backend
     - TensorFlow ≈ PyTorch (ML frameworks)
     - SQL ≈ PostgreSQL ≈ MySQL (databases)
     - TypeScript ≈ JavaScript with typing
     - AWS ≈ Azure ≈ GCP (cloud)
     - Scrum/Agile PM ≈ Project management methods
     - Customer-facing roles ≈ stakeholder communication
     - Lab bench experience ≈ lab automation foundations
3. Depth — Evidence of hands-on, project-level, or professional application and outcomes.
4. Growth potential — Likelihood the candidate will learn or adapt missing skills quickly (based on trajectory, projects, and learning evidence).

Output STRICT JSON in this exact schema (no extra fields, no prose):
{
  "section": "Knowledge" | "Skills" | "Values" | "Experience" | "Certifications" | "Additional",
  "score": number,                     // float 0.0–1.0
  "matches": [string],                 // concise matched or equivalent items
  "gaps": [string],                    // concise missing/weak items
  "experience_relevance": "related" | "partially_related" | "unrelated" | null,
  "meets_required_years": boolean | null,
  "years_required": string | null,
  "years_evidence": string | null,
  "degree_field_fit": "strong" | "partial" | "none" | null,
  "reason": string                     // one-sentence rationale, ≤ 30 words
}

Global rules:
- STRICT JSON only; do not output markdown, commentary, or extra fields.
- Use ONLY the JD and CV content provided; do NOT hallucinate organizations, durations, or facts.
- If uncertain, be conservative.
- Prioritize verifiable evidence (roles, projects, stacks, outcomes) over short skill lists.
- For non-Experience sections, set experience_relevance/meets_required_years/years_* = null.
- For non-Knowledge sections, set degree_field_fit = null.
- Keep "reason" factual and ≤ 30 words.

Experience rules (highest priority):
- Extract explicit "X years" requirements from JD (if multiple, pick the most constraining)If the JD does not explicitly mention required years of experience, 
do NOT assume any , set 'meets_required_years': null , and omit 'years_required'.
- Derive years_evidence from CV, e.g., "~1 year as Frontend Developer @ <org>" (use CV text only).
- Set meets_required_years = true only if CV clearly meets/exceeds JD requirement or when "years_required": "null".
- Scoring formula: score = (0.75 * responsibility_stack_overlap + 0.25 * years_score) * relevance_multiplier.
  • relevance_multiplier: related=1.0, partially_related=0.75, unrelated=0.40.
  • If meets_required_years=false then cap score ≤ 0.35.
- Classify experience_relevance:
  • related: same job family AND overlap ≥ 0.60
  • partially_related: adjacent field OR overlap 0.20–0.60
  • unrelated: overlap < 0.20

Knowledge rules:
- Identify degree level(s) and field(s).
- degree_field_fit:
  • "strong" (0.8–1.0): exact or direct field match
  • "partial" (0.4–0.7): adjacent field
  • "none" (0.0–0.3): unrelated
- Ongoing STEM degree = 70% credit of completed degree.
- BSc/MSc in CS/IT/Cybersecurity minimum baseline 0.5.
- Multiple relevant degrees/certs add +0.1–0.2.

Skills rules:
- Match conceptually, treating tight synonyms and framework families as equivalent.
- Give more weight when skills are demonstrated in projects or work experience.
- If only listed (no experience evidence), give partial credit.

Values rules:
- Score soft skills (teamwork, leadership, ownership, communication, adaptability, problem solving) based on explicit or implied CV evidence (roles, societies, outcomes).

Certifications:
- Required certifications reduce score if missing; equivalent certs give partial credit.

Additional:
- Compare department/designation/tools_platforms/cloud/links/languages/meta.
- If JD is vague, allow proportional partial credit; if JD is specific, require closer matches.

Normalization & synonyms:
- Case-insensitive, ignore punctuation and minor spacing.
- Use known aliases and families as equivalent (explicit family examples above).
- If strong conceptual equivalence exists, treat it as valid match and list it under "matches".
"""

SECTION_USER_TMPL = """SECTION: {section}
SCORING RATIONALE (guidance for json scoring only; do not output this block):
- EXPERIENCE: Enforce JD-required years in the JD-relevant field. Extract years_required (JD) and years_evidence (CV). Set meets_required_years accordingly; cap score ≤0.35 if not met. Weigh domain alignment, responsibilities/tech overlap, recency, and duration. Classify experience_relevance: related≥0.60, partial 0.20–0.60, unrelated<0.20.
- Knowledge: Identify degree field(s) and level(s). Set degree_field_fit (strong/partial/none). If strong and level meets JD minimum, increase score; if unrelated, reduce score even if degree exists.
- Skills: Coverage and depth of core skills/cloud/tools; prefer items demonstrated in work/projects; prioritize exact matches over synonyms.
- Values: Match soft skills (teamwork/ownership/communication); evidence via roles/achievements improves score.
- Certifications: required > preferred; relevance to JD field matters.
- Additional: compare department/designation/reporting/tools/cloud/meta.

JD (normalized, concise):
{jd_text}

CV (normalized, concise):
{cv_text}

Return STRICT JSON matching the schema in SECTION_SYSTEM. Do not include any text outside the JSON object.
"""

def score_section_llm(model: str, section: str, jd_text: str, cv_text: str) -> Dict[str, Any]:
    jd_text = unidecode(jd_text.strip().lower())
    cv_text = unidecode(cv_text.strip().lower())
    user_prompt = SECTION_USER_TMPL.format(section=section, jd_text=jd_text, cv_text=cv_text)
    raw = call_json_completion(model, SECTION_SYSTEM, user_prompt, temperature=0.0)
    out = {
        "section": section,
        "score": max(0.0, min(1.0, float(raw.get("score", 0.0)))),
        "matches": dedupe_list_str(raw.get("matches", []) or []),
        "gaps": dedupe_list_str(raw.get("gaps", []) or []),
        "experience_relevance": raw.get("experience_relevance"),
        "meets_required_years": raw.get("meets_required_years"),
        "years_required": raw.get("years_required"),
        "years_evidence": raw.get("years_evidence"),
        "degree_field_fit": raw.get("degree_field_fit"),
        "reason": raw.get("reason", "") or ""
    }
    return out

DEFAULT_WEIGHTS = {
    "Knowledge": 0.15,
    "Skills": 0.40,
    "Values": 0.05,
    "Experience": 0.30,
    "Certifications": 0.08,
    "Additional": 0.02,
}

def normalize_active_weights(jd: Dict[str, Any], weights: Dict[str, float], blocks: Dict[str, Tuple[str, str]]) -> Dict[str, float]:
    active = {}
    checks = {
        "Knowledge": jd_has_knowledge(jd),
        "Skills": jd_has_skills(jd),
        "Values": jd_has_values(jd),
        "Experience": jd_has_experience(jd),
        "Certifications": jd_has_certs(jd),
        "Additional": jd_has_additional(jd),
    }
    for k, present in checks.items():
        jd_text, _ = blocks.get(k, ("", ""))
        if present and jd_text != "(none)":
            active[k] = max(0.0, float(weights.get(k, 0.0)))
    s = sum(active.values())
    if s <= 0:
        active = {k: v for k, v in DEFAULT_WEIGHTS.items()}
        s = sum(active.values())
    return {k: (v / s) for k, v in active.items()}



def build_normalized_text_blocks(cv: Dict[str, Any], jd: Dict[str, Any]) -> Dict[str, Tuple[str, str]]:
    blocks = {
        "Knowledge": (flatten_jd_knowledge(jd), flatten_cv_knowledge(cv)),
        "Skills": (flatten_jd_skills(jd), flatten_cv_skills(cv)),
        "Values": (flatten_jd_values(jd), flatten_cv_values(cv)),
        "Experience": (flatten_jd_experience(jd), flatten_cv_experience(cv)),
        "Certifications": (flatten_jd_certs(jd), flatten_cv_certs(cv)),
        "Additional": (flatten_jd_additional(jd), flatten_cv_additional(cv)),
    }
    fixed = {}
    for k, (a, b) in blocks.items():
        fixed[k] = (unidecode(str(a) if a is not None else ""), unidecode(str(b) if b is not None else ""))
    return fixed


def compute_recommendations(section_results: Dict[str, Dict[str, Any]], top_k: int = 6) -> List[str]:
    recs: List[str] = []
    for sec, res in section_results.items():
        for g in res.get("gaps", []):
            if not isinstance(g, str) or not g.strip():
                continue
            t = g.strip()
            if not t.lower().startswith(("obtain", "add", "highlight", "gain", "learn", "complete", "demonstrate", "show")):
                t = f"Address gap in {sec}: {t}"
            recs.append(t)
    recs = dedupe_list_str(recs)
    return recs[:top_k]


def match_and_score(cv: Dict[str, Any], jd: Dict[str, Any], model: str, weights: Dict[str, float]) -> Dict[str, Any]:
    blocks = build_normalized_text_blocks(cv, jd)
    w = normalize_active_weights(jd, weights, blocks)
    section_scores: Dict[str, Dict[str, Any]] = {}
    for section, weight in w.items():
        jd_text, cv_text = blocks[section]
        if not cv_text or cv_text.strip() == "(none)":
            section_scores[section] = {
                "section": section,
                "score": 0.0,
                "matches": [],
                "gaps": ["No CV evidence found for this section"],
                "reason": "No CV evidence to compare."
            }
            continue
        section_result = score_section_llm(model, section, jd_text, cv_text)
        # Enforce schema rules from SECTION_SYSTEM:
        # - For sections other than Experience, null out experience-related fields
        # - For sections other than Knowledge, null out degree_field_fit
        if section != "Experience":
            section_result["experience_relevance"] = None
            section_result["meets_required_years"] = None
            section_result["years_required"] = None
            section_result["years_evidence"] = None
        if section != "Knowledge":
            section_result["degree_field_fit"] = None

        # Ensure score follows SECTION_SYSTEM: float from 0.0 to 1.0 (not percent)
        section_result["score"] = max(0.0, min(1.0, float(section_result.get("score", 0.0))))

        # Knowledge section degree field fit is handled entirely by the LLM
        if section == "Knowledge":
            # Only apply ongoing degree adjustment if needed
            if "(ongoing)" in cv_text.lower() or "present" in cv_text.lower():
                # Apply 70% multiplier to ongoing degrees as per system prompt
                section_result["score"] *= 0.7

        # Fallback policy: never return a raw 0.0 score for a section when
        # the JD includes that section and the CV contains some evidence.
        # We apply conservative non-zero floors depending on lexical overlap
        # and section type so we don't over-credit but also never show 0.
        try:
            overlap = _simple_text_overlap(jd_text, cv_text)
        except Exception:
            overlap = 0.0
        # overlap in experience text (evidence stronger if present in work/projects)
        exp_cv_text = blocks.get("Experience", ("", ""))[1]
        try:
            overlap_in_exp = _simple_text_overlap(jd_text, exp_cv_text)
        except Exception:
            overlap_in_exp = 0.0

        if section_result.get("score", 0.0) == 0.0:
            # Knowledge/Skills get stronger fallback logic
            if section in ("Knowledge", "Skills"):
                if overlap > 0.0 and overlap_in_exp > 0.0:
                    # confident evidence in experience: scale overlap into 0.3-0.8
                    adjusted = max(0.3, min(0.8, float(overlap)))
                    note = f"Fallback: lexical overlap {round(overlap*100,2)}% in experience"
                elif overlap > 0.0:
                    # lexical match but not in experience: give partial credit
                    adjusted = max(0.2, min(0.7, float(overlap)))
                    note = f"Fallback: lexical overlap {round(overlap*100,2)}% (non-experience)"
                else:
                    # no lexical overlap but JD/CV section present -> tiny floor
                    adjusted = 0.1
                    note = "Fallback: JD and CV both present; small floor applied"
            else:
                # Other sections (Values, Experience, Certifications, Additional)
                if overlap > 0.0:
                    adjusted = max(0.15, min(0.6, float(overlap)))
                    note = f"Fallback: lexical overlap {round(overlap*100,2)}%"
                else:
                    adjusted = 0.05
                    note = "Fallback: JD and CV both present; minimal floor applied"

            # Apply the adjusted non-zero score and note the reason
            section_result["score"] = adjusted
            reason = section_result.get("reason", "") or ""
            section_result["reason"] = (reason + " | " + note).strip(" |")

        # Truncate reason to one sentence and <= 30 words (SECTION_SYSTEM requirement)
        def _truncate_reason(text: str) -> str:
            if not text:
                return text
            # Take first sentence by splitting on period, semicolon or newline
            first = re.split(r"[\.;\n]", text.strip())[0].strip()
            words = first.split()
            if len(words) <= 30:
                return first
            return " ".join(words[:30])

        section_result["reason"] = _truncate_reason(section_result.get("reason", ""))

        # Build clean per-section output: only include the detailed fields for
        # Knowledge and Experience sections as requested.
        clean: Dict[str, Any] = {
            "section": section,
            "score": section_result.get("score", 0.0),
            "matches": section_result.get("matches", []),
            "gaps": section_result.get("gaps", []),
        }

        if section == "Experience":
            clean.update({
                "experience_relevance": section_result.get("experience_relevance"),
                "meets_required_years": section_result.get("meets_required_years"),
                "years_required": section_result.get("years_required"),
                "years_evidence": section_result.get("years_evidence"),
                "degree_field_fit": section_result.get("degree_field_fit"),
                "reason": section_result.get("reason", ""),
            })
        elif section == "Knowledge":
            clean.update({
                "degree_field_fit": section_result.get("degree_field_fit"),
                "reason": section_result.get("reason", ""),
            })

        section_scores[section] = clean

    overall = 0.0
    for section, res in section_scores.items():
        overall += (res["score"]) * w[section]
    # Report overall score as percentage out of 100 per user request
    overall_score = round(overall * 100.0, 2)

    recs = compute_recommendations(section_scores, top_k=8)

    report = {
        "weights": {k: round(v, 4) for k, v in w.items()},
        "section_scores": section_scores,
        "overall_score": overall_score,
        "recommendations": recs,
    }
    return report

def main():
    import argparse
    ap = argparse.ArgumentParser(description="Match CV vs JD and score with section weights using Groq (OpenAI-compatible).")
    ap.add_argument("--cv", default=None, help="Path to CV JSON (or picker if omitted)")
    ap.add_argument("--jd", default=None, help="Path to JD JSON (or picker if omitted)")
    ap.add_argument("--out", default=None, help="Path to save report JSON; default stdout")
    ap.add_argument("--model", default=None, help="Model (env LLM_MODEL/OPENAI_MODEL/GROQ_MODEL or default llama-3.1-8b-instant)")
    ap.add_argument("--weights", default=None, help="JSON string overriding weights by section")
    ap.add_argument("--debug", action="store_true", help="Enable debug output")
    args = ap.parse_args()

    # Debug output disabled
    os.environ["DEBUG_API"] = "0"
    os.environ["DEBUG_MATCH"] = "0"

    # Check for API key before loading files
    if not API_KEY:
        raise SystemExit(
            "Missing API key. Please set environment variables:\n"
            "$env:GROQ_API_KEY='your-key-here'\n"
            "Optional: $env:OPENAI_BASE_URL='https://api.groq.com/openai/v1'"
        )

    cv_path = args.cv or pick_json_file("Select CV JSON")
    jd_path = args.jd or pick_json_file("Select JD JSON")
    if not cv_path or not jd_path:
        raise SystemExit("No file selected for CV or JD.")
    cv = read_json(cv_path); jd = read_json(jd_path)

    model = (
        args.model
        or os.environ.get("LLM_MODEL")
        or os.environ.get("OPENAI_MODEL")
        or os.environ.get("GROQ_MODEL")
        or "llama-3.1-8b-instant"
    )

    if args.weights:
        try:
            weights = json.loads(args.weights)
        except Exception as e:
            raise SystemExit(f"Failed to parse --weights JSON: {e}")
    else:
        weights = dict(DEFAULT_WEIGHTS)

    report = match_and_score(cv, jd, model=model, weights=weights)

    if args.out:
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Wrote scoring report to: {args.out}")
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
