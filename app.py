import utils.net
import utils.clients
import utils.http_session
import utils.transport
import utils.session
import os, json
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

import extract_cv
import extract_jd
import extract_personal
import predict_score

app = FastAPI(title="CV ↔ JD Extract & Score (Groq-compatible)")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"]
)

def _read_bytes(f: UploadFile) -> bytes:
    data = f.file.read()
    f.file.close()
    return data

def _model_fallback(model: Optional[str]) -> str:
    return (
        model
        or os.environ.get("LLM_MODEL")
        or os.environ.get("OPENAI_MODEL")
        or os.environ.get("GROQ_MODEL")
        or "llama-3.1-8b-instant"
    )

def _to_text_from_upload(upload: UploadFile, prefer_pdf_to_text_module) -> str:
    name = (upload.filename or "").lower()
    blob = _read_bytes(upload)
    if name.endswith(".pdf"):
        tmp = Path("tmp_upload.pdf")
        tmp.write_bytes(blob)
        if not hasattr(prefer_pdf_to_text_module, "pdf_to_text"):
            raise HTTPException(status_code=500, detail="pdf_to_text not available in module.")
        text = prefer_pdf_to_text_module.pdf_to_text(str(tmp))
        try: tmp.unlink(missing_ok=True)
        except Exception: pass
        return text
    # assume UTF-8 text file
    try:
        return blob.decode("utf-8")
    except Exception:
        raise HTTPException(status_code=400, detail="Non-PDF must be UTF-8 text.")

@app.get("/", response_class=HTMLResponse)
def index():
    html_path = Path(__file__).with_name("index.html")
    if not html_path.exists():
        return HTMLResponse("<h1>index.html not found</h1>", status_code=404)
    return HTMLResponse(html_path.read_text(encoding="utf-8"))

@app.get("/healthz")
def healthz():
    return {"ok": True}

@app.post("/api/extract/cv")
async def api_extract_cv(file: UploadFile = File(...), model: Optional[str] = Form(None)):
    try:
        text = _to_text_from_upload(file, extract_cv)
        result = extract_cv.extract_all(text, model=_model_fallback(model))
        return JSONResponse(result)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"CV extraction failed: {e}")

@app.post("/api/extract/jd")
async def api_extract_jd(file: UploadFile = File(...), model: Optional[str] = Form(None)):
    try:
        text = _to_text_from_upload(file, extract_jd)
        result = extract_jd.extract_all(text, model=_model_fallback(model))
        return JSONResponse(result)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"JD extraction failed: {e}")

@app.post("/api/extract/personal")
async def api_extract_personal(file: UploadFile = File(...), model: Optional[str] = Form(None)):
    try:
        text = _to_text_from_upload(file, extract_personal)
        result = extract_personal.extract_personal_info(text, model=_model_fallback(model))
        return JSONResponse(result)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Personal extraction failed: {e}")

@app.post("/api/score")
async def api_score(
    cv_json_file: UploadFile = File(None),
    jd_json_file: UploadFile = File(None),
    cv_json_text: Optional[str] = Form(None),
    jd_json_text: Optional[str] = Form(None),
    model: Optional[str] = Form(None),
    weights: Optional[str] = Form(None),
):
    try:
        if cv_json_file:
            cv = json.loads(_read_bytes(cv_json_file).decode("utf-8"))
        elif cv_json_text:
            cv = json.loads(cv_json_text)
        else:
            raise HTTPException(status_code=400, detail="Provide CV JSON via file or text.")

        if jd_json_file:
            jd = json.loads(_read_bytes(jd_json_file).decode("utf-8"))
        elif jd_json_text:
            jd = json.loads(jd_json_text)
        else:
            raise HTTPException(status_code=400, detail="Provide JD JSON via file or text.")

        w = dict(predict_score.DEFAULT_WEIGHTS)
        if weights:
            try:
                w.update(json.loads(weights))
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"Invalid weights JSON: {e}")

        report = predict_score.match_and_score(cv, jd, model=_model_fallback(model), weights=w)
        output_path = Path("score_result.json")
        output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return JSONResponse(report)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Scoring failed: {e}")

if __name__ == "__main__":
    uvicorn.run(app, host="localhost", port=8001)
