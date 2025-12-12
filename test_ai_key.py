# test_ai_key.py (place next to repo or anywhere)
import sys
import google.generativeai as genai

if len(sys.argv) < 2:
    print("Usage: python test_ai_key.py <KEY>")
    sys.exit(1)
key = sys.argv[1]
try:
    genai.configure(api_key=key)
    models = [m.name for m in genai.list_models() if 'generateContent' in m.supported_generation_methods]
    print("OK - models available:", models[:10])
except Exception as e:
    print("ERROR:", e)