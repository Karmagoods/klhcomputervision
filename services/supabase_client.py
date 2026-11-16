import os
from dotenv import load_dotenv
from supabase import Client, create_client

# Load .env if present
load_dotenv()

def _get_setting(key: str, default: str = "") -> str:
    """Safely retrieves a configuration key from Streamlit secrets or OS env."""
    try:
        import streamlit as st
        if hasattr(st, "secrets") and key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return os.environ.get(key, default).strip()

SUPABASE_URL = _get_setting("SUPABASE_URL")
SUPABASE_KEY = _get_setting("SUPABASE_KEY") or _get_setting("SUPABASE_ANON_KEY")

supabase: Client = None

if SUPABASE_URL and SUPABASE_KEY:
    try:
        supabase = create_client(SUPABASE_URL, SUPABASE_KEY)
    except Exception as e:
        print(f"Warning: Failed to initialize Supabase client: {e}")
        supabase = None
