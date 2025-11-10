# SPB Recruitment Management AI

A FastAPI-based web service for extracting and scoring CVs (Curriculum Vitae) and JDs (Job Descriptions) using AI models compatible with Groq/OpenAI. This tool helps in recruitment processes by automating data extraction and candidate-job matching.

## Features

- **CV Extraction**: Extract structured data from CV documents (PDF or text).
- **JD Extraction**: Extract structured data from Job Description documents (PDF or text).
- **Personal Info Extraction**: Extract personal details like name, email, phone, and address from CVs.
- **Scoring**: Match CVs against JDs and generate scoring reports with customizable weights.
- **API Endpoints**: RESTful APIs for easy integration.
- **Groq/OpenAI Compatibility**: Supports multiple AI models via environment variables.

## Prerequisites

- Python 3.8+
- API key for Groq or OpenAI (set as environment variable)

## Installation

1. Clone the repository:

   ```bash
   git clone <repository-url>
   cd spb-in-recruitment-mgmt-ai
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements_app.txt
   ```

   For specific modules, you can install from their respective requirements files:

   - `pip install -r requirements_extract_cv.txt`
   - `pip install -r requirements_extract_jd.txt`
   - `pip install -r requirements_predict_score.txt`

## Environment Variables

Set the following environment variables:

- `GROQ_API_KEY` or `OPENAI_API_KEY`: Your API key for the AI service.
- Optional: `LLM_MODEL`, `OPENAI_MODEL`, `GROQ_MODEL` to specify the model (defaults to "llama-3.1-8b-instant").

You can create a `.env` file in the root directory:

```
GROQ_API_KEY=your_groq_api_key_here
```

## Running the Application

Start the FastAPI server:

```bash
python app.py
```

The server will run on `http://localhost:8001`.

Visit `http://localhost:8001` for the web interface (if `index.html` exists), or use the API endpoints directly.

## API Endpoints

### Health Check

- **GET** `/healthz`
  - Returns: `{"ok": true}`

### Extract CV

- **POST** `/api/extract/cv`
  - Parameters:
    - `file`: UploadFile (PDF or text file)
    - `model`: Optional[str] (AI model to use)
  - Returns: JSON with extracted CV data

### Extract JD

- **POST** `/api/extract/jd`
  - Parameters:
    - `file`: UploadFile (PDF or text file)
    - `model`: Optional[str] (AI model to use)
  - Returns: JSON with extracted JD data

### Extract Personal Info

- **POST** `/api/extract/personal`
  - Parameters:
    - `file`: UploadFile (PDF or text file)
    - `model`: Optional[str] (AI model to use)
  - Returns: JSON with personal info (name, email, phone, address)

### Score CV vs JD

- **POST** `/api/score`
  - Parameters:
    - `cv_json_file`: Optional[UploadFile] (CV JSON file)
    - `jd_json_file`: Optional[UploadFile] (JD JSON file)
    - `cv_json_text`: Optional[str] (CV JSON as text)
    - `jd_json_text`: Optional[str] (JD JSON as text)
    - `model`: Optional[str] (AI model to use)
    - `weights`: Optional[str] (JSON string for custom weights)
  - Returns: JSON scoring report
  - Saves report to `score_result.json`

## Usage Examples

### Using cURL

Extract CV:

```bash
curl -X POST "http://localhost:8001/api/extract/cv" -F "file=@cv.pdf"
```

Extract Personal Info:

```bash
curl -X POST "http://localhost:8001/api/extract/personal" -F "file=@cv.txt"
```

Score CV and JD:

```bash
curl -X POST "http://localhost:8001/api/score" \
  -F "cv_json_file=@cv.json" \
  -F "jd_json_file=@jd.json"
```

### Using Python

```python
import requests

# Extract personal info
url = "http://localhost:8001/api/extract/personal"
files = {'file': open('cv.txt', 'rb')}
response = requests.post(url, files=files)
print(response.json())
```

## Project Structure

- `app.py`: Main FastAPI application with endpoints.
- `extract_cv.py`: Module for CV data extraction.
- `extract_jd.py`: Module for JD data extraction.
- `extract_personal.py`: Module for personal info extraction.
- `predict_score.py`: Module for scoring CVs against JDs.
- `requirements_*.txt`: Dependency files for different modules.
- `cv.json`, `jd.json`: Sample data files.
- `score_result.json`: Output file for scoring results.

## Contributing

1. Fork the repository.
2. Create a feature branch.
3. Make your changes.
4. Test thoroughly.
5. Submit a pull request.

## License

This project is licensed under the MIT License - see the LICENSE file for details.
