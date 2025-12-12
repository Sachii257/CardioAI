#!/usr/bin/env python
import sys
import threading
import time

def import_app():
    global result, error
    try:
        print("Starting app import...")
        import app
        result = "SUCCESS"
        print("✓ App imported!")
    except Exception as e:
        error = str(e)
        result = "ERROR"
        print(f"Error: {e}")

result = None
error = None

thread = threading.Thread(target=import_app, daemon=True)
thread.start()
thread.join(timeout=8)

if thread.is_alive():
    print("TIMEOUT: Import took longer than 8 seconds")
    sys.exit(1)
elif result == "SUCCESS":
    print("App imported successfully")
elif result == "ERROR":
    print(f"Import failed: {error}")
    sys.exit(1)

