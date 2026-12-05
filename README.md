# Project 1: AI Prompt Automation Studio

Standalone HTML5 chatbot frontend + Flask, LangChain, and Google Gemini backend implementing the three hackathon tasks:

1. **Task 1 — Ecommerce Automation**: Feasibility, benefits, operational risks, and mitigation strategies.
2. **Task 2 — Medical Domain Automation**: 5 advantages, 5 disadvantages, risks, and mitigations—emphasizing human oversight, patient safety, privacy, and AI strictly as decision support.
3. **Task 3 — AI vs Quantum Computing**: Low, Medium, and High criticality comparison with 5 meaningful comparison points per tier, strengths, limitations, and suitable use cases.

## Quick Start (One-Click)

1. Ensure `GOOGLE_API_KEY` is configured in `..\.env` (`C:\Users\srira\Downloads\files\hackathon-suite\.env`) or `.\.env`:
   ```env
   GOOGLE_API_KEY=your_actual_gemini_api_key
   GEMINI_MODEL=gemini-2.5-flash
   FLASK_DEBUG=false
   ```
2. Double-click **`run.bat`** inside `project1_prompt_automation\`.
   - Uses the shared `..\.venv` environment.
   - Verifies dependencies and `.env` status.
   - Starts Flask on `http://127.0.0.1:5001/` (avoiding duplicate server instances).
   - Opens your default browser automatically.
3. To stop the server, press **`Ctrl+C`** in the `run.bat` console window or close the window.

## Files

- `index.html` — Pure standalone HTML5 chatbot page (zero Jinja syntax).
- `static/style.css` — Modern ChatGPT-style dark/light responsive UI styling.
- `static/script.js` — Client-side interactions, `/api/status` & `/api/run` calls, structured rendering, theme toggle, and Copy Response.
- `run.bat` — One-click Windows launcher.
- `app.py` — Local Flask server and `--open-browser` launcher.
- `blueprint.py` — Flask routes (`/`, `/api/status`, `/api/run`) serving `index.html` directly.
- `gemini_service.py` — Secure `.env` loading, key validation, and Gemini error handling.
- `prompt_chains.py` — LangChain `ChatPromptTemplate` chains and Pydantic structured output schemas.
- `tests/test_project1.py` — Automated unit and route tests.

## Running Automated Tests

From `hackathon-suite\`:

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s project1_prompt_automation/tests -v
```
