"""Streamlit Community Cloud entry point for the rule-only public demo."""

import os
import runpy
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["APP_OFFLINE_DEMO"] = "true"

runpy.run_module("app.ui.streamlit_app", run_name="__main__")
