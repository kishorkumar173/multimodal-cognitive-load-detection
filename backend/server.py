import os
import sys
import json
import shutil
import signal
import subprocess
from datetime import datetime
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RESULTS_DIR = PROJECT_ROOT / "results" / "realtime"

CSV_FILE = RESULTS_DIR / "live_predictions.csv"

FRAME_FILE = RESULTS_DIR / "latest_frame.jpg"

SESSION_HISTORY_DIR = RESULTS_DIR / "session_history"

REALTIME_SCRIPT = (
    PROJECT_ROOT
    / "src"
    / "realtime"
    / "realtime_cognitive_load_v4.py"
)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
SESSION_HISTORY_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# FASTAPI
# ============================================================

app = FastAPI(
    title="Cognitive Load AI API",
    version="1.3.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# GLOBAL PROCESS
# ============================================================

inference_process = None
active_session_id = None
active_session_started_at = None


# ============================================================
# UTILITIES
# ============================================================

def safe_float(value, default=0.0):
    try:
        number = float(value)
        if pd.isna(number):
            return default
        return number
    except Exception:
        return default


def read_predictions():
    if not CSV_FILE.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(CSV_FILE)
    except Exception as error:
        print(f"CSV read error: {error}")
        return pd.DataFrame()


def calculate_summary(df):
    if df.empty:
        return {
            "total_windows": 0,
            "low": 0,
            "medium": 0,
            "high": 0,
            "low_percent": 0.0,
            "medium_percent": 0.0,
            "high_percent": 0.0,
            "mean_confidence": 0.0,
            "median_latency": 0.0,
            "p95_latency": 0.0,
            "transitions": 0,
        }

    predictions = (
        df["prediction"]
        .astype(str)
        .str.upper()
    )

    total = len(predictions)

    low = int((predictions == "LOW").sum())
    medium = int((predictions == "MEDIUM").sum())
    high = int((predictions == "HIGH").sum())

    transitions = int(
        (predictions != predictions.shift()).sum()
    )

    if transitions > 0:
        transitions -= 1

    confidence = pd.to_numeric(
        df["confidence"],
        errors="coerce"
    )

    latency = pd.to_numeric(
        df["inference_latency_ms"],
        errors="coerce"
    )

    return {
        "total_windows": total,
        "low": low,
        "medium": medium,
        "high": high,
        "low_percent": (low / total) * 100 if total else 0.0,
        "medium_percent": (medium / total) * 100 if total else 0.0,
        "high_percent": (high / total) * 100 if total else 0.0,
        "mean_confidence": safe_float(confidence.mean()),
        "median_latency": safe_float(latency.median()),
        "p95_latency": safe_float(latency.quantile(0.95)),
        "transitions": transitions,
    }


def dominant_state(summary):
    values = {
        "LOW": summary["low"],
        "MEDIUM": summary["medium"],
        "HIGH": summary["high"],
    }

    if not any(values.values()):
        return "NONE"

    return max(
        values,
        key=values.get
    )


def create_session_id():
    return datetime.now().strftime(
        "SESSION_%Y%m%d_%H%M%S"
    )


def archive_current_session():
    """
    Save the completed live_predictions.csv as a permanent
    session archive so the React dashboard can show history.
    """

    global active_session_id
    global active_session_started_at

    df = read_predictions()

    if df.empty:
        return None

    session_id = (
        active_session_id
        or create_session_id()
    )

    summary = calculate_summary(df)

    first_elapsed = (
        safe_float(df["elapsed_seconds"].iloc[0])
        if "elapsed_seconds" in df.columns
        else 0.0
    )

    last_elapsed = (
        safe_float(df["elapsed_seconds"].iloc[-1])
        if "elapsed_seconds" in df.columns
        else 0.0
    )

    duration_seconds = max(
        0.0,
        last_elapsed - first_elapsed
    )

    dominant = dominant_state(summary)

    created_at = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    session_dir = SESSION_HISTORY_DIR / session_id
    session_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    archived_csv = session_dir / "predictions.csv"
    archived_json = session_dir / "summary.json"

    shutil.copy2(
        CSV_FILE,
        archived_csv
    )

    metadata = {
        "session_id": session_id,
        "created_at": created_at,
        "duration_seconds": duration_seconds,
        "dominant_state": dominant,
        **summary,
    }

    archived_json.write_text(
        json.dumps(
            metadata,
            indent=2
        ),
        encoding="utf-8"
    )

    print(
        f"Session archived: {session_id}"
    )

    return metadata


def start_inference_process():
    global inference_process
    global active_session_id
    global active_session_started_at

    if inference_process is not None:
        if inference_process.poll() is None:
            return

    if not REALTIME_SCRIPT.exists():
        raise FileNotFoundError(
            f"Realtime engine not found:\n"
            f"{REALTIME_SCRIPT}"
        )

    # Fresh live file for each new session.
    if CSV_FILE.exists():
        try:
            CSV_FILE.unlink()
        except PermissionError as error:
            raise RuntimeError(
                "Could not reset live_predictions.csv. "
                "Make sure another program is not locking it."
            ) from error

    if FRAME_FILE.exists():
        try:
            FRAME_FILE.unlink()
        except PermissionError:
            pass

    active_session_id = create_session_id()
    active_session_started_at = datetime.now()

    print()
    print("=" * 60)
    print("STARTING REAL-TIME COGNITIVE LOAD ENGINE")
    print("=" * 60)
    print(f"Session : {active_session_id}")
    print(f"Engine  : {REALTIME_SCRIPT}")
    print("=" * 60)

    creationflags = 0

    if os.name == "nt":
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP

    inference_process = subprocess.Popen(
        [
            sys.executable,
            str(REALTIME_SCRIPT),
        ],
        cwd=str(PROJECT_ROOT),
        creationflags=creationflags,
    )


def stop_inference_process():
    global inference_process
    global active_session_id
    global active_session_started_at

    if inference_process is not None:

        if inference_process.poll() is None:
            print(
                "Stopping real-time cognitive-load engine..."
            )

            if os.name == "nt":
                try:
                    inference_process.send_signal(
                        signal.CTRL_BREAK_EVENT
                    )
                except Exception:
                    inference_process.terminate()
            else:
                inference_process.terminate()

            try:
                inference_process.wait(
                    timeout=8
                )
            except subprocess.TimeoutExpired:
                inference_process.kill()

    inference_process = None

    # Archive after the engine has stopped writing.
    archived = archive_current_session()

    active_session_id = None
    active_session_started_at = None

    return archived


# ============================================================
# API
# ============================================================

@app.get("/api/health")
def health():
    running = (
        inference_process is not None
        and inference_process.poll() is None
    )

    return {
        "status": "ok",
        "engine_running": running,
        "model": "CNN-GRU",
        "fusion": "Multimodal",
        "visual_signal": True,
        "behaviour_signal": True,
    }


@app.post("/api/start")
def start():
    try:
        start_inference_process()

        return {
            "success": True,
            "message": "Real-time monitoring started",
            "session_id": active_session_id,
        }

    except Exception as error:
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "message": str(error),
            }
        )


@app.post("/api/stop")
def stop():
    archived = stop_inference_process()

    return {
        "success": True,
        "message": "Real-time monitoring stopped",
        "archived_session": archived,
    }


@app.get("/api/latest")
def latest():
    df = read_predictions()

    if df.empty:
        return {
            "available": False,
            "prediction": "WAITING",
            "confidence": 0,
            "prob_low": 0,
            "prob_medium": 0,
            "prob_high": 0,
            "latency": 0,
            "window_number": 0,
            "elapsed_seconds": 0,
        }

    row = df.iloc[-1]

    return {
        "available": True,
        "prediction": str(
            row.get("prediction", "WAITING")
        ).upper(),
        "confidence": safe_float(
            row.get("confidence", 0)
        ),
        "prob_low": safe_float(
            row.get("prob_low", 0)
        ),
        "prob_medium": safe_float(
            row.get("prob_medium", 0)
        ),
        "prob_high": safe_float(
            row.get("prob_high", 0)
        ),
        "latency": safe_float(
            row.get("inference_latency_ms", 0)
        ),
        "window_number": int(
            safe_float(
                row.get("window_number", 0)
            )
        ),
        "elapsed_seconds": safe_float(
            row.get("elapsed_seconds", 0)
        ),
    }


@app.get("/api/history")
def history():
    df = read_predictions()

    if df.empty:
        return {"data": []}

    df = df.tail(60).copy()

    records = []

    for _, row in df.iterrows():
        records.append({
            "window": int(
                safe_float(
                    row.get("window_number", 0)
                )
            ),
            "time": safe_float(
                row.get("elapsed_seconds", 0)
            ),
            "prediction": str(
                row.get("prediction", "")
            ).upper(),
            "confidence": safe_float(
                row.get("confidence", 0)
            ),
            "low": safe_float(
                row.get("prob_low", 0)
            ),
            "medium": safe_float(
                row.get("prob_medium", 0)
            ),
            "high": safe_float(
                row.get("prob_high", 0)
            ),
            "latency": safe_float(
                row.get("inference_latency_ms", 0)
            ),
        })

    return {"data": records}


@app.get("/api/summary")
def summary():
    return calculate_summary(
        read_predictions()
    )


@app.get("/api/sessions")
def sessions():
    session_records = []

    if not SESSION_HISTORY_DIR.exists():
        return {"sessions": []}

    for session_dir in SESSION_HISTORY_DIR.iterdir():

        if not session_dir.is_dir():
            continue

        summary_file = (
            session_dir / "summary.json"
        )

        if not summary_file.exists():
            continue

        try:
            data = json.loads(
                summary_file.read_text(
                    encoding="utf-8"
                )
            )

            session_records.append(data)

        except Exception as error:
            print(
                f"Could not read session "
                f"{session_dir.name}: {error}"
            )

    session_records.sort(
        key=lambda item: item.get(
            "created_at",
            ""
        ),
        reverse=True,
    )

    return {
        "sessions": session_records
    }


@app.get("/api/frame")
def frame():
    if not FRAME_FILE.exists():
        return JSONResponse(
            status_code=404,
            content={
                "available": False,
                "message": "Camera frame not available yet.",
            },
        )

    return FileResponse(
        FRAME_FILE,
        media_type="image/jpeg",
        headers={
            "Cache-Control": (
                "no-store, no-cache, "
                "must-revalidate, max-age=0"
            ),
            "Pragma": "no-cache",
        },
    )


@app.get("/")
def root():
    return {
        "service": "Cognitive Load AI API",
        "status": "running",
        "docs": "/docs",
    }


# ============================================================
# SERVER
# ============================================================

if __name__ == "__main__":
    import uvicorn

    print()
    print("=" * 60)
    print("COGNITIVE LOAD AI - FASTAPI SERVER")
    print("=" * 60)
    print()
    print("API   : http://127.0.0.1:8000")
    print("Docs  : http://127.0.0.1:8000/docs")
    print("Frame : http://127.0.0.1:8000/api/frame")
    print("Sessions: http://127.0.0.1:8000/api/sessions")
    print()
    print("=" * 60)

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000,
        reload=False,
    )
