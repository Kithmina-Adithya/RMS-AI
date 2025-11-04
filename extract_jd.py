import os
import sys
import re
import json
from pathlib import Path
from typing import Any, Dict, List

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
    import fitz  
except ImportError:
    fitz = None

try:
    from openai import OpenAI
except ImportError as e:
    raise SystemExit("OpenAI SDK not installed. Run: pip install --upgrade openai") from e

client = OpenAI(
    base_url=os.getenv("OPENAI_BASE_URL"),
    api_key=os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY")
)

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox
except Exception:
    tk = None
    filedialog = None
    messagebox = None


def pick_input_file() -> str:
    """
    Open a native file dialog to select a PDF/TXT.
    Returns an absolute path or an empty string on cancel.
    """
    if filedialog is not None:
        try:
            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            path = filedialog.askopenfilename(
                title="Select Job Description (PDF or TXT)",
                filetypes=[("PDF files", "*.pdf"), ("Text files", "*.txt"), ("All files", "*.*")]
            )
            root.destroy()
            return path or ""
        except Exception:
            pass
    try:
        p = input("Enter path to the Job Description (.pdf or .txt), or press Enter to cancel: ").strip()
        return p
    except KeyboardInterrupt:
        return ""


def pick_output_file(default_name: str = "jd.json", initial_dir: str | None = None) -> str:
    """
    Ask where to save the output JSON.
    Returns an absolute path or empty string on cancel.
    """
    if filedialog is not None:
        try:
            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            path = filedialog.asksaveasfilename(
                title="Save Extracted JD JSON",
                initialdir=initial_dir or "",
                initialfile=default_name,
                defaultextension=".json",
                filetypes=[("JSON files", "*.json")]
            )
            root.destroy()
            return path or ""
        except Exception:
            pass
    try:
        p = input("Enter output JSON path (or press Enter to print to console): ").strip()
        return p
    except KeyboardInterrupt:
        return ""

def pdf_to_text(pdf_path: str) -> str:
    if fitz is None:
        raise RuntimeError("PyMuPDF not installed. Run: pip install PyMuPDF")
    doc = fitz.open(pdf_path)
    pages: List[str] = []
    for i in range(len(doc)):
        pages.append(doc[i].get_text("text"))
    raw = "\n".join(pages)
    txt = unidecode(raw)
    txt = re.sub(r"(\w)-\n(\w)", r"\1\2", txt)  
    txt = re.sub(r"[ \t]+\n", "\n", txt)       
    txt = re.sub(r"\n{3,}", "\n\n", txt)        
    return txt.strip()


def try_load_json(s: str) -> Any:
    """Robust JSON parsing; remove code fences and trailing commas."""
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    s = re.sub(r",\s*([}\]])", r"\1", s)
    return json.loads(s)


def call_json_completion(model: str, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> Dict[str, Any]:
    """
    Calls Chat Completions with response_format=json_object (Groq-compatible).
    IMPORTANT: Prompts include the word 'json' to satisfy the API constraint.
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

SHARED_RULES = """
General json rules (very important):
- Output STRICT JSON only. No prose, no markdown, no comments.
- If a field is unknown, use null or [] (never "N/A").
- Do not hallucinate. Only include information stated or unambiguously implied by the JD text.
- Preserve original spellings for product/tool names and titles.
- Dates and numbers may remain free text if that’s how the JD states them.
"""

SYS_KNOWLEDGE = f"""
You parse job descriptions. Extract ONLY 'Knowledge' (education & domain knowledge).
Return json exactly with this schema:

{{
  "Knowledge": {{
    "degree_levels": [string],      // e.g., "Bachelor's", "Master's", "PhD"
    "fields":        [string],      // e.g., "Computer Science", "STEM"
    "domain_knowledge": [string],   // e.g., "ML engineering", "cloud computing"
    "nice_to_have":  [string]       // optional knowledge that is not mandatory
  }}
}}
{SHARED_RULES}
Guidelines:
- Collect explicit degree requirements and their fields (e.g., “BSc in Computer Science”, “STEM”, “MBA in Marketing”).
- If an umbrella is mentioned (e.g., “STEM”, “Business & Management”, “Health & Medical”), include the umbrella AND any specific fields named.
- Do NOT put programming languages, frameworks, tools, or clouds (e.g., Python, AWS, Azure) into 'fields'; those belong in Skills (or Cloud) instead.
- Use 'nice_to_have' only for non-mandatory knowledge if the JD marks it as preferred.
- 'fields' must contain disciplines or umbrellas (e.g., "Computer Science", "Software Engineering", "Information Technology",
  "Data Science", "Cyber/Information Security", "Digital Forensics", "Electrical/Electronic Engineering", "Mathematics",
  "Statistics", "Physics", "Chemistry") and broader umbrellas such as "STEM", "Business & Management", "Finance & Accounting",
  "Economics", "Law & Legal", "Health & Medical", "Life Sciences", "Social Sciences", "Psychology & Behavioral",
  "Education & Teaching", "Arts, Design & Communication", "Marketing & Sales", "Human Resources", "Hospitality & Tourism",
  "Architecture & Built Environment", "Agriculture & Environmental", "Linguistics & Languages", "Public Policy & Governance".
  If an umbrella is mentioned, include the umbrella token in 'fields' and also include any specific subfields named.
- Do NOT put tools/languages/cloud vendors/frameworks (e.g., Python, PyTorch, Docker, AWS, Azure) in 'fields'. Those belong in Skills.
  Keep functional areas like "ML engineering", "backend API development", "cloud computing", "data engineering", "cybersecurity"
  in 'domain_knowledge'.
- Use 'nice_to_have' for preferred knowledge only when the JD marks them as "preferred"/"nice to have"/"plus".

"""

USER_KNOWLEDGE = """JD TEXT (extract Knowledge only):
{jd_text}
"""

SYS_SKILLS = f"""\
You parse job descriptions. Extract ONLY technical skills as 'Skills'.
Return json exactly with this schema:

{{
  "Skills": {{
    "categories": [
      {{
        "name": "Programming Languages" | "Libraries/Frameworks" | "Tools/Platforms" | "Databases" | "Cloud" | "MLOps" | "Security" | "Other",
        "items": [string]
      }}
    ],
    "flat": [string]
  }}
}}
{SHARED_RULES}
Guidelines:
- Include languages (e.g., Python), frameworks (e.g., PyTorch), cloud (e.g., AWS, Azure), APIs, backend skills, etc.
- If the JD mentions security measures or standards, list them under "Security".
- 'flat' must be a deduplicated union of all category items.
"""

USER_SKILLS = """JD TEXT (extract Skills — technical only):
{jd_text}
"""

SYS_VALUES = f"""
You parse job descriptions. Extract ONLY soft skills/culture traits as 'Values'.
Return json exactly with this schema:

{{
  "Values": [
    {{ "name": string, "evidence": string|null }}
  ]
}}
{SHARED_RULES}
Guidelines:
- Examples: "Teamwork", "Innovation", "Leadership", "Ownership", "Communication".
- 'evidence' is an optional short phrase (<= 25 words) from the JD; null if nothing explicit.
- Do NOT include technical skills here.
"""

USER_VALUES = """JD TEXT (extract Values — soft skills only):
{jd_text}
"""

SYS_EXPERIENCE = f"""
You parse job descriptions. Extract 'Experience' including explicit years and responsibilities.
Return json exactly with this schema:

{{
  "Experience": {{
    "requirements": [
      {{
        "years": string|null,        // e.g., "5+ years", "3+ years"
        "area":  string|null,        // area/domain the years apply to
        "description": string        // concise statement
      }}
    ],
    "responsibilities": [string]     // action/impact bullets from duties/roles sections
  }}
}}
{SHARED_RULES}
Guidelines:
- Convert lines like "5+ years of X" and "3+ years leading Y" into requirements with years/area.
- Extract responsibilities from sections like "Responsibilities/Roles/Duties & Tasks".
- Keep bullets short, action-oriented, and non-duplicative.
"""

USER_EXPERIENCE = """JD TEXT (extract Experience — requirements & responsibilities):
{jd_text}
"""

# ---- Certifications ----
SYS_CERTS = f"""
You parse job descriptions. Extract ONLY certifications as 'Certifications'.
Return json exactly with this schema:

{{
  "Certifications": [
    {{
      "name":          string|null,
      "issuer":        string|null,
      "required":      boolean|null,   // true if mandatory, false if nice-to-have, null if unclear
      "credential_id": string|null
    }}
  ]
}}
{SHARED_RULES}
Guidelines:
- Include vendor certs (e.g., AWS/Azure), security certs, or specific exams if present.
- If none explicitly mentioned, return an empty list [].
"""

USER_CERTS = """JD TEXT (extract Certifications only):
{jd_text}
"""
SYS_ADDITIONAL = f"""
You parse job descriptions. Extract ONLY additional meta-information as 'Additional'.
Return json exactly with this schema:

{{
  "Additional": {{
    "department":    string|null,
    "designation":   string|null,
    "reports_to":    string|null,
    "supervises":    [string],
    "authority":     [string],
    "substitute_for": string|null,
    "tools_platforms":[string],
    "cloud":         [string],
    "links":         [string],
    "other":         [string]
  }}
}}
{SHARED_RULES}
Guidelines:
- If a 'Department' or 'Report directly to' is present, capture it.
- Extract 'authority' and 'substitute for' if explicitly present.
- Put miscellaneous but relevant extras under 'other'.
"""

USER_ADDITIONAL = """JD TEXT (extract Additional only):
{jd_text}
"""

def extract_all(jd_text: str, model: str) -> Dict[str, Any]:
    sections = []
    sections.append(call_json_completion(model, SYS_KNOWLEDGE,  USER_KNOWLEDGE.format(jd_text=jd_text)))
    sections.append(call_json_completion(model, SYS_SKILLS,     USER_SKILLS.format(jd_text=jd_text)))
    sections.append(call_json_completion(model, SYS_VALUES,     USER_VALUES.format(jd_text=jd_text)))
    sections.append(call_json_completion(model, SYS_EXPERIENCE, USER_EXPERIENCE.format(jd_text=jd_text)))
    sections.append(call_json_completion(model, SYS_CERTS,      USER_CERTS.format(jd_text=jd_text)))
    sections.append(call_json_completion(model, SYS_ADDITIONAL, USER_ADDITIONAL.format(jd_text=jd_text)))

    merged: Dict[str, Any] = {
        "Knowledge": {
            "degree_levels": [],
            "fields": [],
            "domain_knowledge": [],
            "nice_to_have": []
        },
        "Skills": {"categories": [], "flat": []},
        "Values": [],
        "Experience": {"requirements": [], "responsibilities": []},
        "Certifications": [],
        "Additional": {
            "department": None, "designation": None, "reports_to": None,
            "supervises": [], "authority": [], "substitute_for": None,
            "tools_platforms": [], "cloud": [], "links": [], "other": []
        },
    }

    for part in sections:
        for k, v in part.items():
            if k == "Knowledge":
                for subk in merged["Knowledge"].keys():
                    if isinstance(v.get(subk), list):
                        merged["Knowledge"][subk].extend(v.get(subk, []))
                    else:
                        merged["Knowledge"][subk] = v.get(subk, merged["Knowledge"][subk])
            elif k == "Skills":
                merged["Skills"]["categories"].extend(v.get("categories", []))
                merged["Skills"]["flat"].extend(v.get("flat", []))
            elif k == "Values":
                merged["Values"].extend(v or [])
            elif k == "Experience":
                merged["Experience"]["requirements"].extend(v.get("requirements", []))
                merged["Experience"]["responsibilities"].extend(v.get("responsibilities", []))
            elif k == "Certifications":
                merged["Certifications"].extend(v or [])
            elif k == "Additional":
                for subk in merged["Additional"].keys():
                    if isinstance(merged["Additional"][subk], list):
                        merged["Additional"][subk].extend(v.get(subk, []))
                    else:
                        merged["Additional"][subk] = v.get(subk, merged["Additional"][subk])

    def dedupe(seq: List[Any]) -> List[Any]:
        seen = set()
        out = []
        for x in seq:
            key = json.dumps(x, sort_keys=True, ensure_ascii=False) if isinstance(x, dict) else str(x).strip()
            if key and key not in seen:
                seen.add(key)
                out.append(x)
        return out

    merged["Knowledge"]["degree_levels"]   = sorted(set([s for s in merged["Knowledge"]["degree_levels"] if isinstance(s, str) and s.strip()]))
    merged["Knowledge"]["fields"]          = sorted(set([s for s in merged["Knowledge"]["fields"] if isinstance(s, str) and s.strip()]))
    merged["Knowledge"]["domain_knowledge"]= sorted(set([s for s in merged["Knowledge"]["domain_knowledge"] if isinstance(s, str) and s.strip()]))
    merged["Knowledge"]["nice_to_have"]    = sorted(set([s for s in merged["Knowledge"]["nice_to_have"] if isinstance(s, str) and s.strip()])) if merged["Knowledge"]["nice_to_have"] is not None else []

    merged["Skills"]["flat"] = sorted(set(
        s.strip() for s in merged["Skills"]["flat"] if isinstance(s, str) and s.strip()
    ))

    clean_categories = []
    seen_pairs = set()
    for cat in merged["Skills"]["categories"]:
        name = (cat or {}).get("name", "Other")
        items = [i for i in (cat or {}).get("items", []) if isinstance(i, str) and i.strip()]
        items = list(dict.fromkeys(items))
        key = (name, tuple(items))
        if key not in seen_pairs:
            seen_pairs.add(key)
            clean_categories.append({"name": name, "items": items})
    merged["Skills"]["categories"] = clean_categories

    merged["Values"] = dedupe(merged["Values"])
    merged["Experience"]["requirements"] = dedupe(merged["Experience"]["requirements"])
    merged["Experience"]["responsibilities"] = dedupe(merged["Experience"]["responsibilities"])
    merged["Certifications"] = dedupe(merged["Certifications"])

    for subk in ["supervises", "authority", "tools_platforms", "cloud", "links", "other"]:
        merged["Additional"][subk] = sorted(set([s for s in merged["Additional"][subk] if isinstance(s, str) and s.strip()]))

    return merged

def run_gui_flow(default_model: str) -> None:
    in_path = pick_input_file()
    if not in_path:
        return

    p = Path(in_path)
    if not p.exists():
        if messagebox is not None:
            messagebox.showerror("Error", f"File not found:\n{p}")
        else:
            print(f"File not found: {p}")
        return
    try:
        if p.suffix.lower() == ".pdf":
            jd_text = pdf_to_text(str(p))
        else:
            jd_text = p.read_text(encoding="utf-8")
    except Exception as e:
        if messagebox is not None:
            messagebox.showerror("Error reading file", str(e))
        else:
            print(f"Error reading file: {e}")
        return

    model = (
        os.environ.get("LLM_MODEL")
        or os.environ.get("OPENAI_MODEL")
        or os.environ.get("GROQ_MODEL")
        or default_model
    )

    try:
        result = extract_all(jd_text, model=model)
    except Exception as e:
        if messagebox is not None:
            messagebox.showerror("Extraction error", str(e))
        else:
            print(f"Extraction error: {e}")
        return

    default_name = f"{p.stem}_jd.json"
    out_path = pick_output_file(default_name=default_name, initial_dir=str(p.parent))
    if not out_path:
        out_path = str(p.with_name(default_name))
    try:
        Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        if messagebox is not None:
            messagebox.showinfo("Done", f"JD extracted successfully.\nSaved to:\n{out_path}")
        else:
            print(json.dumps(result, ensure_ascii=False, indent=2))
    except Exception as e:
        if messagebox is not None:
            messagebox.showerror("Save error", str(e))
        else:
            print(f"Save error: {e}")

def main():
    path = None
    out_path = None
    model = (
        os.environ.get("LLM_MODEL")
        or os.environ.get("OPENAI_MODEL")
        or os.environ.get("GROQ_MODEL")
        or "llama-3.1-8b-instant"
    )
    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i] == "--out" and i + 1 < len(args):
            out_path = args[i + 1]
            i += 2
        elif args[i] == "--model" and i + 1 < len(args):
            model = args[i + 1]
            i += 2
        else:
            if path is None:
                path = args[i]
            i += 1

    if not path and filedialog is not None:
        run_gui_flow(default_model=model)
        return

    if not path:
        picked = pick_input_file()
        if not picked:
            return
        path = picked

    p = Path(path)
    if not p.exists():
        print(f"File not found: {p}")
        sys.exit(1)

    if p.suffix.lower() == ".pdf":
        jd_text = pdf_to_text(str(p))
    else:
        jd_text = p.read_text(encoding="utf-8")

    result = extract_all(jd_text, model=model)

    if out_path:
        Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        default_name = f"{p.stem}_jd.json"
        out_path = str(p.with_name(default_name))
        Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

