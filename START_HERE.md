# Start and use the resume analyzer

This guide runs the **local offline demo** on Windows PowerShell. It extracts
skills with the checked-in rule taxonomy and produces template suggestions. It
does not use `.env`, training data, a model checkpoint, MiniLM, or an external
model API. Its score is weighted skill coverage, not a validated hiring score.

## 1. Prepare the environment

Open PowerShell in the project root (the directory containing `README.md`).
Use the existing Python 3.11 virtual environment:

```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip install -r requirements\demo.txt
```

If `.venv` does not exist, create it first with `py -3.11 -m venv .venv`.
Installing the Python packages may require internet access; running the demo
afterward does not download models. Keep `data\taxonomy\dev_seed_skills.csv`
and `data\taxonomy\aliases.yaml` in the checkout.

## 2. Start the app

In the same PowerShell window:

```powershell
$env:APP_OFFLINE_DEMO = 'true'
.\.venv\Scripts\python.exe -m streamlit run app\ui\streamlit_app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false
```

Open <http://127.0.0.1:8501> in a browser. The page should show an **Offline
demo** notice. To check that the server responds from another PowerShell
window:

```powershell
Invoke-WebRequest http://127.0.0.1:8501/_stcore/health -UseBasicParsing
```

The expected status is `200` with response body `ok`. If port 8501 is already
in use, check <http://127.0.0.1:8501> before starting another instance. Do not
assume a response on that port came from the command above.

## 3. Analyze a resume

1. Select **Paste text**, or choose **Upload a file** for a text-based PDF,
   DOCX, or TXT resume. Scanned PDFs without a text layer cannot be read.
2. Enter the job description.
3. Tick the local processing consent box and select **Analyse**.
4. Review the **Missing**, **Matched**, and **Also on your resume** tabs. Each
   skill includes evidence from the input. Only add a suggested skill to a
   resume if it is true.

For a quick check, paste `Skills: Python, SQL, Docker` as the resume and use
these job description lines:

```text
Required: Python, SQL, Kafka
Nice to have: Docker
```

Kafka should appear as missing. Weighted coverage is 2.5 / 3.5, about 71%;
semantic similarity shows `n/a` in offline mode.

## 4. Stop the app

Press `Ctrl+C` in the PowerShell window running Streamlit. To clear the flag
from that window, run `Remove-Item Env:APP_OFFLINE_DEMO`.

For the broader project setup, architecture, and evaluation work, see
[README.md](README.md). The offline demo does not require those components.
