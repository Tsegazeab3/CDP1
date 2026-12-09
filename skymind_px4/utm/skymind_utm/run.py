"""Start the SkyMind UTM server on this laptop: python3 -m skymind_utm.run [--port 8800]"""
import argparse

import uvicorn

from . import db, seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8800)
    a = ap.parse_args()
    seed.run()
    print(f"SkyMind UTM running: http://{a.host}:{a.port}")
    uvicorn.run("skymind_utm.app:app", host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
