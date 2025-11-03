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

try:
    from unidecode import unidecode
except Exception:  
    def unidecode(x: str) -> str:
        return x

try:
    from openai import OpenAI
except ImportError as e:
    raise SystemExit("OpenAI SDK not installed. Run: pip install --upgrade openai") from e

client = OpenAI(
    base_url=os.getenv("OPENAI_BASE_URL"),
    api_key=os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY")
)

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

def flatten_cv_knowledge(cv: Dict[str, Any]) -> str:
    items = cv.get("Knowledge", []) or []
    lines = []
    for it in items:
        if not isinstance(it, dict): 
            continue
        deg = it.get("degree")
        field = it.get("field")
        inst = it.get("institution")
        dates = " - ".join([d for d in [it.get("start_date"), it.get("end_date")] if d])
        ongoing = " (ongoing)" if it.get("ongoing") else ""
        parts = [p for p in [deg, field, inst, dates] if p]
        if parts:
            lines.append(" / ".join(parts) + ongoing)
    return "\n".join(lines) if lines else "(none)"


def flatten_cv_skills(cv: Dict[str, Any]) -> str:
    flat = cv.get("Skills", {}).get("flat", []) or []
    flat = dedupe_list_str(flat)
    return ", ".join(flat) if flat else "(none)"

def flatten_cv_values(cv: Dict[str, Any]) -> str:
    vals = cv.get("Values", []) or []
    names = []
    for v in vals:
        if isinstance(v, dict) and v.get("name"):
            names.append(v["name"])
        elif isinstance(v, str):
            names.append(v)
    names = dedupe_list_str(names)
    return ", ".join(names) if names else "(none)"

def flatten_cv_experience(cv: Dict[str, Any]) -> str:
    exp = cv.get("Experience", {}) or {}
    projs = exp.get("ProjectExperiences", []) or []
    works = exp.get("WorkExperiences", []) or []
    lines = []
    for it in projs:
        if not isinstance(it, dict):
            continue
        t = it.get("title") or "(project)"
        role = it.get("role") or ""
        org = it.get("organization") or ""
        tech = ", ".join(it.get("tech_stack", []) or [])
        hi  = "; ".join(it.get("highlights", []) or [])
        lnks= ", ".join(it.get("links", []) or [])
        line = f"[Project] {t} | Role: {role} | Org: {org} | Stack: {tech} | Highlights: {hi} | Links: {lnks}"
        lines.append(line.strip(" |"))
    for it in works:
        if not isinstance(it, dict):
            continue
        t = it.get("title") or "(role)"
        comp = it.get("company") or ""
        tech = ", ".join(it.get("tech_stack", []) or [])
        resp = "; ".join(it.get("responsibilities", []) or [])
        ach  = "; ".join(it.get("achievements", []) or [])
        lnks = ", ".join(it.get("links", []) or [])
        line = f"[Work] {t} @ {comp} | Stack: {tech} | Resp: {resp} | Ach: {ach} | Links: {lnks}"
        lines.append(line.strip(" |"))
    return "\n".join(lines) if lines else "(none)"

def flatten_cv_certs(cv: Dict[str, Any]) -> str:
    certs = cv.get("Certifications", []) or []
    names = []
    for c in certs:
        if isinstance(c, dict):
            nm = c.get("name")
            iss = c.get("issuer")
            if nm and iss:
                names.append(f"{nm} ({iss})")
            elif nm:
                names.append(nm)
    names = dedupe_list_str(names)
    return ", ".join(names) if names else "(none)"

def flatten_cv_additional(cv: Dict[str, Any]) -> str:
    add = cv.get("Additional", {}) or {}
    parts = []
    for k in ["languages", "awards", "publications", "volunteering", "interests", "links", "other"]:
        vals = add.get(k, []) or []
        if vals:
            parts.append(f"{k}: {', '.join(dedupe_list_str(vals))}")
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
    flat = jd.get("Skills", {}).get("flat", []) or []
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
    return bool(jd.get("Skills", {}).get("flat"))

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
You are an ATS-style CV-vs-JD matcher with strong priority on WORK EXPERIENCE relevance and REQUIRED YEARS checks.
Score how well the CV satisfies the JD for ONE section only.
Return strict json exactly in this schema:

{
  "section": "Knowledge" | "Skills" | "Values" | "Experience" | "Certifications" | "Additional",
  "score": number,                     // float from 0.0 to 1.0 (not percent)
  "matches": [string],                 // concise matched items
  "gaps": [string],                    // concise missing/insufficient items
  "experience_relevance": "related" | "partially_related" | "unrelated" | null,
  "meets_required_years": boolean | null, // only for Experience; otherwise null
  "years_required": string | null,        // e.g., "3+ years in Data Engineering" (from JD) — Experience only
  "years_evidence": string | null,        // e.g., "~2 years as Data Engineer @ X" (from CV) — Experience only
  "degree_field_fit": "strong" | "partial" | "none" | null, // only for Knowledge; otherwise null
  "reason": string                     // one-sentence rationale (<= 30 words)
}

Global rules:
- Output STRICT json; no prose, no markdown.
- Use only the provided JD and CV text; do not hallucinate.
- Be conservative: if unsure, prefer lower scores.
- Prefer verifiable WORK EXPERIENCE (roles, responsibilities, achievements, bullets, stack) over list-only claims.
- For sections other than "Experience", set experience_relevance/meets_required_years/years_* to null.
- For sections other than "Knowledge", set degree_field_fit to null.

Experience (highest priority):
- Extract required years:
  • If JD states years for a relevant field, set years_required to that JD phrase; otherwise null.
  • If JD has multiple relevant year reqs, pick the most constraining (highest) for the core role.
  • If JD years are vague (e.g., "several years"), choose a conservative lower bound (e.g., 2).
- Find closest CV evidence in that field and express as years_evidence: "~N years as <role> @ <org>".
- Set meets_required_years = true only if CV clearly meets/exceeds JD required years in the JD-relevant field; else false.
- Scoring rubric:
  • responsibility/stack overlap (~0.75) + years satisfaction (~0.25).
  • relevance multiplier: related×1.00; partially_related×0.75; unrelated×0.40.
  • If meets_required_years=false, CAP final score at ≤ 0.35 (partial credit still allowed).
- experience_relevance thresholds:
  • related            : same field/job family AND ≥0.60 overall overlap (responsibilities+stack)
  • partially_related  : adjacent field OR 0.20–0.60 overlap
  • unrelated          : different job family OR <0.20 overlap

Knowledge:
- Identify degree level(s) AND degree field(s) explicitly.
- Set degree_field_fit:
  - "strong": degree field clearly aligns with JD domain/role responsibilities.
  - "partial": somewhat related or broader STEM without direct alignment.
  - "none": unrelated field.
- If JD sets a minimum level and CV meets it with strong alignment, score materially higher; if none, score materially lower.

Skills:
- Match exact skills and tight synonyms or closely related terms; prioritize evidence in work/projects over list-only.
- Give higher scores for demonstrated skills in experience over listed skills.
- Partial matches (e.g., "Python" for "programming in Python") should contribute to score.

Values:
- Match soft skills like teamwork, innovation, ownership, communication, leadership, problem solving etc., based on evidence in CV.
- Evidence via roles/achievements improves score; if JD lists none, be conservative.

CERTIFICATIONS
- Required > preferred. Missing required should meaningfully reduce score even if preferred exist.
- Consider near-equivalent versions cautiously.

ADDITIONAL
- Compare department/designation/reporting/tools_platforms/cloud/languages/meta.
- If JD is unspecific, score by proportional overlap
- If JD is specific, require close matches for higher scores.

NORMALIZATION & SYNONYMS
- Normalize for matching: lowercase, trim, collapse hyphen/space (e.g., "node js"≈"node.js").
- Treat alias groups as equivalent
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
    user_prompt = (
        SECTION_USER_TMPL.format(section=section)
        + jd_text.strip() + "\n\nCV (normalized):\n" + cv_text.strip()
    )
    result = call_json_completion(model, SECTION_SYSTEM, user_prompt, temperature=0.0)
    result = {
        "section": section,
        "score": max(0.0, min(1.0, float(result.get("score", 0.0)))),
        "matches": result.get("matches", []) or [],
        "gaps": result.get("gaps", []) or [],
        "reason": result.get("reason", "") or "",
    }
    result["matches"] = dedupe_list_str(result["matches"])
    result["gaps"] = dedupe_list_str(result["gaps"])
    return result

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
        section_result = score_section_llm(model, section, jd_text, cv_text)
        section_result["score"] = round(section_result["score"] * 100.0, 2)
        section_scores[section] = section_result

    overall = 0.0
    for section, res in section_scores.items():
        overall += (res["score"] / 100.0) * w[section]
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
    ap.add_argument("--cv", default=r"D:\Groq_match\outputs\CV_output\CV - Shashika Rathnayake(SE) - Intern (1).json")
    ap.add_argument("--jd", default=r"D:\Groq_match\outputs\JD_output\JD Template 1_jd.json")
    ap.add_argument("--out", default=None, help="Path to save report JSON; default stdout")
    ap.add_argument("--model", default=None, help="Model (env LLM_MODEL/OPENAI_MODEL/GROQ_MODEL or default llama-3.1-8b-instant)")
    ap.add_argument("--weights", default=None, help="JSON string overriding weights by section")
    args = ap.parse_args()

    cv = read_json(args.cv)
    jd = read_json(args.jd)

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
