import os
import sys
import json
import re
from pathlib import Path
from typing import Any, Dict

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

BASE_URL = os.getenv("OPENAI_BASE_URL")
if not BASE_URL.startswith(("http://", "https://")):
    BASE_URL = "https://" + BASE_URL
BASE_URL = BASE_URL.rstrip("/")

API_KEY = (os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY") or "").strip()
if not API_KEY:
    raise SystemExit("Missing API key. Set GROQ_API_KEY or OPENAI_API_KEY in your environment.")

try:
    client = OpenAI(base_url=BASE_URL, api_key=API_KEY, timeout=30.0, max_retries=2)
except TypeError:
    # Older SDKs may not support timeout/max_retries
    client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

# Optional file picker
try:
    import tkinter as tk
    from tkinter import filedialog
except Exception:
    tk = None
    filedialog = None


def pick_input_file() -> str:
    """
    Open a native file dialog to select a PDF/TXT. If Tk isn't available, prompt in the terminal.
    Returns an absolute path or an empty string on cancel.
    """
    if filedialog is not None:
        try:
            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            root.update()
            path = filedialog.askopenfilename(
                title="Select CV (PDF or TXT)",
                filetypes=[("PDF files", "*.pdf"), ("Text files", "*.txt"), ("All files", "*.*")],
            )
            root.destroy()
            return path or ""
        except Exception:
            pass

    try:
        p = input("Enter path to your CV (.pdf or .txt), or press Enter to cancel: ").strip()
        return p
    except KeyboardInterrupt:
        return ""


def pdf_to_text(pdf_path: str) -> str:
    if fitz is None:
        raise RuntimeError("PyMuPDF not installed. Run: pip install PyMuPDF")

    # Open and close the document safely
    with fitz.open(pdf_path) as doc:
        pages = []
        for page in doc:
            try:
                t = page.get_text("text") or ""
            except Exception:
                t = ""
            pages.append(t)

    raw = "\n".join(pages)
    if not raw.strip():
        # Fallback: try block-level text when simple extraction is empty
        with fitz.open(pdf_path) as doc:
            pages = []
            for page in doc:
                try:
                    blocks = page.get_text("blocks") or []
                    pages.append("\n".join(b[4] for b in blocks if isinstance(b, (list, tuple)) and len(b) >= 5))
                except Exception:
                    pages.append("")
            raw = "\n".join(pages)
    # NOTE: For scanned PDFs (no embedded text), consider OCR (pytesseract) here.

    # Normalize
    txt = unidecode(raw)
    txt = re.sub(r"\r\n?", "\n", txt)            # normalize newlines
    txt = re.sub(r"(?<=\w)-\n(?=\w)", "", txt)
    txt = re.sub(r"[ \t]+\n", "\n", txt)         # trim trailing spaces
    txt = re.sub(r"\n{3,}", "\n\n", txt)         # collapse extra blank lines

    return txt.strip()



def try_load_json(s: str) -> Any:
    """Load JSON; strip code fences and repair common trailing comma issues."""
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\s*```$", "", s)
    s = re.sub(r",\s*([}\]])", r"\1", s)  # remove trailing commas
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return {}



def call_json_completion(model: str, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> Dict[str, Any]:
    """
    Use Chat Completions with JSON mode against Groq's OpenAI-compatible endpoint.
    """
    try:
        resp = client.chat.completions.create(
            model=model,
            temperature=temperature,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        content = (resp.choices[0].message.content or "{}").strip()
        return try_load_json(content) or {}
    except Exception:
        return {}




SHARED_RULES = """
General json rules (very important):
- Output STRICT JSON only. No prose, no markdown, no comments.
- If a field is unknown, use null or an empty list [] (never "N/A").
- Never invent content not present in the CV text.
- Preserve original spellings for names, institutions, and award titles.
- Dates can be free text as found (e.g., "2019–2023", "Jun 2021 - Present").
"""

SYS_KNOWLEDGE = """
You are an expert CV parser. Extract ONLY formal academic degrees or diplomas and Education section under 'Knowledge'.
Return STRICT JSON with this exact schema:

{
  "Knowledge": [
    {
      "degree":        string|null,
      "field":         string|null,
      "institution":   string|null,
      "location":      string|null,
      "start_date":    string|null,
      "end_date":      string|null,
      "ongoing":       boolean|null,
      "gpa":           string|null,
      "honors":        [string],
      "notable_courses":[string],
      "thesis":        string|null
    }
  ]
}

Rules (critical):
- INCLUDE ONLY formal degrees/diplomas (e.g., BSc/BS, BA, BEng, MSc/MS, MA, MEng, MBA, PhD/Doctorate, PG Diploma, HND).
- EXCLUDE short courses, MOOCs, bootcamps, trainings, certificates, professional exams (e.g., Coursera, Udemy, AWS, Azure, IELTS).
- IF a line mixes awards/certificates with degrees, extract ONLY the degree (ignore the certificate).
- ONE OBJECT PER DEGREE; do not merge multiple degrees into one item.
- 'ongoing' = true if text indicates Present/Current/Reading; when ongoing=true, set end_date=null.
- Prefer the most informative span for 'degree' (e.g., "Bachelor of Science (BSc)" not just "BSc").

Field extraction (very important):
- If the degree text explicitly contains a field (e.g., "BSc in Cyber Security and Digital Forensics", "Bachelor of Science (Computer Science)"):
  • Set "field" to that phrase (preserve casing).
  • If multiple fields are joined by "and", "/", "," or "&", keep them in a single string separated by "; " (e.g., "Cyber Security; Digital Forensics").
- If the field is only implied by the degree acronym (e.g., "BBA"), infer the canonical field ("Business Administration"); otherwise leave null.
- Do NOT copy generic skills or tools into "field" (e.g., Python, Docker etc. are NOT fields).

Output only the JSON. No comments. No extra keys.

""" + SHARED_RULES + """
Clarifications:
- 'ongoing' is true if still enrolled (present/current).
"""


USER_KNOWLEDGE = """CV TEXT (extract Knowledge/education only):
{cv_text}
"""

SYS_SKILLS = """
You are an expert CV parser. Extract ONLY concrete technical skills and return STRICT JSON in this schema:

{
  "Skills": {
    "categories": [
      { "name": string, "items": [string] }
    ],
    "flat": [string]
  }
}

MANDATORY RULES
- Strict JSON only. No prose, no comments, no extra keys.
- Output ZERO empty categories. If a category has no items, DO NOT include it.
- If nothing technical is present, return {"Skills":{"categories":[],"flat":[]}} (do not invent).
- Every token MUST appear in the CV text.

INCLUDE (technical only)
- Programming languages; libraries/frameworks; APIs/standards; tools/platforms; databases; cloud services; big-data/streaming; MLOps/DevOps; testing/CI/CD; infra-as-code; OS shells (e.g., Bash); visualization libs.

EXCLUDE
- Soft skills; duties; titles; generic words (“programming”, “tools”); academic disciplines (e.g., “Computer Science”, “Cyber Security”) unless explicitly listed in a Skills/Technical section as skills; emails/phones/URLs.

EVIDENCE PRIORITY
- Prefer items that appear in Work/Project bullets/summaries (“built with…”, “using…”, “stack: …”) over standalone lists. Keep both if present.

NORMALIZATION & CANONICALIZATION
- Keep canonical tokens: “Python”, “C++”, “Node.js”, “scikit-learn”, “PyTorch”, “TensorFlow”, “OpenCV”, “PostgreSQL”, “MySQL”, “MongoDB”, “Redis”, “Kafka”, “Spark”, “Airflow”, “Docker”, “Kubernetes”, “Terraform”, “GitHub Actions”, “Jenkins”, “FastAPI”, “Django”, “Flask”, “React”, “Vue”, “Angular”, “Pandas”, “NumPy”, “Matplotlib”, “Plotly”, “Seaborn”, “MLflow”, “Weights & Biases”.
- Treat tight aliases as identical for de-duping (e.g., scikit-learn≈sklearn; Postgres≈PostgreSQL; Node.js≈nodejs; REST≈RESTful; K8s≈Kubernetes).
- Preserve proper brand casing/punctuation (e.g., “Node.js”, “scikit-learn”, “CMake”).

CATEGORIZATION (map to these buckets; use “Other” only if none fit)
- Programming, Libraries/Frameworks, APIs/Standards, Tools/Platforms, Databases, Cloud, Big Data/Streaming, MLOps/DevOps, Testing/CI/CD, Infra as Code, Visualization, OS/Shell, Security, Other.

FORMAT & LIMITS
- Deduplicate case-insensitively; keep original casing in output.
- Each item ≤ 4 words. Each category ≤ 25 items. Total flat ≤ 200 items.
- “flat” must be the de-duplicated union of all category items, sorted A–Z.

VALIDATION PASS (before output)
- Remove any category where items == [].
- Ensure “flat” is non-empty iff any category has items.
"""

USER_SKILLS = """CV TEXT (extract Skills only; follow SYS rules):
{cv_text}

(Notes for you: scan explicit Skills/Technical sections AND experience/project bullets.
Split on commas, slashes, pipes, bullets. Normalize aliases. Do NOT include empty categories.)"""


SYS_VALUES = """
Extract soft skills, work values, and personal traits as an array of strings.
Return:

{
  "Values": [string]
}
""" + SHARED_RULES + """
Examples: "leadership", "teamwork", "adaptability", "attention to detail", "ownership".
"""

USER_VALUES = """CV TEXT (extract Values only):
{cv_text}
"""

SYS_EXPERIENCE = """
Extract both project and work experiences.
Return json exactly with this schema:

{
  "Experience": {
    "ProjectExperiences": [
      {
        "title": string|null,
        "organization": string|null,
        "start_date": string|null,
        "end_date": string|null,
        "ongoing": boolean|null,
        "tech_stack": [string],
        "summary": string|null,
        "bullets": [string]
      }
    ],
    "WorkExperiences": [
      {
        "role": string|null,
        "company": string|null,
        "location": string|null,
        "start_date": string|null,
        "end_date": string|null,
        "ongoing": boolean|null,
        "summary": string|null,
        "bullets": [string]
      }
    ]
  }
}
""" + SHARED_RULES + """
Notes:
- 'ongoing' true if active (present/current).
- 'tech_stack' only for projects; use concise tokens.
"""

USER_EXPERIENCE = """CV TEXT (extract Experience only):
{cv_text}
"""

SYS_CERTS = """
Extract certifications/courses/trainings as structured items.

Return:

{
  "Certifications": [
    {
      "name": string|null,
      "issuer": string|null,
      "date": string|null,
      "credential_id": string|null,
      "url": string|null
    }
  ]
}
""" + SHARED_RULES + """
Rules:
- Only actual certs/courses/trainings.
- Keep date text as-is if present.
"""

USER_CERTS = """CV TEXT (extract Certifications only):
{cv_text}
"""

SYS_ADDITIONAL = """
Extract additional sections as below.

Return:

{
  "Additional": {
    "languages": [string],
    "awards": [string],
    "publications": [string],
    "volunteering": [string],
    "interests": [string],
    "links": [string],
    "other": [string]
  }
}
""" + SHARED_RULES + """
Interpretations:
- 'links' may include ONLY valid web URLs starting with http:// or https:// (e.g., GitHub, Portfolio, LinkedIn, Personal site).
- DO NOT put emails or phone numbers in 'links'. If emails/phones are present, add short labeled entries to 'other' (e.g., "email: name@example.com", "phone: +94...").
- Exclude raw postal addresses from 'links'; put unstructured contact details in 'other' if you want to preserve them.
- Put anything uncaptured but relevant into 'other'.
"""


USER_ADDITIONAL = """CV TEXT (extract Additional only):
{cv_text}
"""

def extract_all(cv_text: str, model: str) -> Dict[str, Any]:
    sections = []
    sections.append(call_json_completion(model, SYS_KNOWLEDGE,  USER_KNOWLEDGE.format(cv_text=cv_text)))
    sections.append(call_json_completion(model, SYS_SKILLS,     USER_SKILLS.format(cv_text=cv_text)))
    sections.append(call_json_completion(model, SYS_VALUES,     USER_VALUES.format(cv_text=cv_text)))
    sections.append(call_json_completion(model, SYS_EXPERIENCE, USER_EXPERIENCE.format(cv_text=cv_text)))
    sections.append(call_json_completion(model, SYS_CERTS,      USER_CERTS.format(cv_text=cv_text)))
    sections.append(call_json_completion(model, SYS_ADDITIONAL, USER_ADDITIONAL.format(cv_text=cv_text)))

    merged: Dict[str, Any] = {
        "Knowledge": [],
        "Skills": {"categories": [], "flat": []},
        "Values": [],
        "Experience": {"ProjectExperiences": [], "WorkExperiences": []},
        "Certifications": [],
        "Additional": {"languages": [], "awards": [], "publications": [], "volunteering": [], "interests": [], "links": [], "other": []},
    }

    for part in sections:
        if not isinstance(part, dict):
            continue
        for k, v in part.items():
            if k == "Knowledge":
                merged["Knowledge"].extend(v or [])
            elif k == "Skills":
                merged["Skills"]["categories"].extend((v or {}).get("categories", []))
                merged["Skills"]["flat"].extend((v or {}).get("flat", []))
            elif k == "Values":
                merged["Values"].extend(v or [])
            elif k == "Experience":
                merged["Experience"]["ProjectExperiences"].extend((v or {}).get("ProjectExperiences", []))
                merged["Experience"]["WorkExperiences"].extend((v or {}).get("WorkExperiences", []))
            elif k == "Certifications":
                merged["Certifications"].extend(v or [])
            elif k == "Additional":
                for subk in merged["Additional"].keys():
                    merged["Additional"][subk].extend((v or {}).get(subk) or [])
    seen_flat = {}
    for s in merged["Skills"]["flat"]:
        if isinstance(s, str):
            k = s.strip()
            if k:
                seen_flat[k.lower()] = k 
    merged["Skills"]["flat"] = sorted(seen_flat.values())

    clean_categories = []
    seen_pairs = set()
    for cat in merged["Skills"]["categories"]:
        if not isinstance(cat, dict):
            continue
        name = (cat.get("name") or "Other").strip() or "Other"
        items = [i.strip() for i in (cat.get("items") or []) if isinstance(i, str) and i.strip()]

        tmp = {}
        for it in items:
            low = it.lower()
            if low not in tmp:
                tmp[low] = it
        items = list(tmp.values())
        key = (name.lower(), tuple(sorted(x.lower() for x in items)))
        if key not in seen_pairs:
            seen_pairs.add(key)
            clean_categories.append({"name": name, "items": items})
    merged["Skills"]["categories"] = clean_categories
    return merged


def main():
    model = (
        os.environ.get("LLM_MODEL")
        or os.environ.get("OPENAI_MODEL")
        or os.environ.get("GROQ_MODEL")
        or "llama-3.1-8b-instant"
    )
    path = None
    out_path = None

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

    if not path:
        print("No input file provided. Opening a file picker...")
        picked = pick_input_file()
        if not picked:
            print("No file selected. Exiting.")
            sys.exit(1)
        path = picked

    p = Path(path)
    if not p.exists():
        print(f"File not found: {p}")
        sys.exit(1)

    if p.suffix.lower() == ".pdf":
        cv_text = pdf_to_text(str(p))
    else:
        cv_text = p.read_text(encoding="utf-8", errors="ignore")

    if len(cv_text) > 100_000:
        cv_text = cv_text[:100_000]

    result = extract_all(cv_text, model=model)

    if not out_path:
        out_path = str(Path(p).with_suffix(".json"))

    Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote JSON to: {out_path}")


if __name__ == "__main__":
    main()
