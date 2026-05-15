import uvicorn
import json
import signal
import sys

def shutdown(sig, frame):
    print("\n[Server] Shutting down cleanly...")
    sys.exit(0)

signal.signal(signal.SIGINT, shutdown)
signal.signal(signal.SIGTERM, shutdown)

if __name__ == "__main__":
    with open("config.json") as f:
        cfg = json.load(f)
    uvicorn.run(
        "app.api:app",
        host=cfg["server"]["host"],
        port=cfg["server"]["port"],
        reload=False
    )