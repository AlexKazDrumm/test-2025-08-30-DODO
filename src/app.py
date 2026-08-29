import os, json, hashlib, cv2
from datetime import datetime
from fastapi import FastAPI, Request, UploadFile, Form
from fastapi.responses import HTMLResponse, RedirectResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pathlib import Path
from .db import Base, engine, SessionLocal, Video, Zone, Analysis
from .processing import process_video, auto_zones, extract_first_frame
from .analyze import per_video_summary
import threading

app = FastAPI(title="TableVision")
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

Base.metadata.create_all(bind=engine)

VIDEOS_DIR = "data/videos"
REPORTS_DIR = "reports"
UNIFORMS = "config/uniforms.yaml"

def _hash_filename(filename: str) -> str:
    return hashlib.sha1((filename + str(datetime.utcnow())).encode()).hexdigest()[:12]

def _first_frame_png_fs(stored_path: str) -> str:
    name = Path(stored_path).stem
    return str(Path("static") / f"{name}_preview.png")

def _first_frame_png_url(stored_path: str) -> str:
    name = Path(stored_path).stem
    return f"/static/{name}_preview.png"

def _run_analysis(video_id: int, stride: int, imgsz: int, conf: float, render_video: bool):
    try:
        with SessionLocal() as s:
            v = s.get(Video, video_id)
            zones_rows = s.query(Zone).filter(Zone.video_id==video_id).all()
            a = s.query(Analysis).filter(Analysis.video_id==video_id)\
                 .order_by(Analysis.created_at.desc()).first()

        if not v:
            raise RuntimeError("video not found")
        zones = [{"id": z.table_id, "polygon": json.loads(z.polygon_json)} for z in zones_rows]
        if not zones:
            raise RuntimeError("zones not set")

        def _progress(pct: int):
            with SessionLocal() as s:
                aa = s.query(Analysis).get(a.id)
                if aa:
                    aa.status = "running"
                    aa.message = f"{pct}%"
                    s.commit()

        with SessionLocal() as s:
            aa = s.query(Analysis).get(a.id)
            if aa:
                aa.status = "running"; aa.message = "0%"; s.commit()

        res = process_video(
            v.stored_path, zones, UNIFORMS, REPORTS_DIR,
            render_video=render_video, stride=stride, imgsz=imgsz, conf=conf,
            progress_cb=_progress
        )

        base = Path(v.stored_path).stem
        summary_csv = str(Path(REPORTS_DIR) / f"summary_{base}.csv")
        per_video_summary(res["events_csv"], summary_csv)

        with SessionLocal() as s:
            aa = s.query(Analysis).get(a.id)
            if aa:
                aa.status = "done"
                aa.message = "100%"
                aa.events_csv = res["events_csv"]
                aa.summary_csv = summary_csv
                aa.video_out = res["video_out"]
                s.commit()

    except Exception as e:
        with SessionLocal() as s:
            s.query(Analysis).filter(Analysis.video_id==video_id).delete()
            s.add(Analysis(video_id=video_id, status="error", message=str(e)))
            s.commit()

@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    with SessionLocal() as s:
        videos = s.query(Video).order_by(Video.uploaded_at.desc()).all()
    return templates.TemplateResponse("index.html", {"request": request, "videos": videos})

@app.post("/upload")
async def upload(request: Request, file: UploadFile):
    os.makedirs(VIDEOS_DIR, exist_ok=True)
    orig_name = file.filename
    h = _hash_filename(orig_name)
    stored_name = f"{h}_{orig_name}"
    stored_path = os.path.join(VIDEOS_DIR, stored_name)

    with open(stored_path, "wb") as f:
        f.write(await file.read())

    cap = cv2.VideoCapture(stored_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = frames / fps if fps>0 else 0.0
    cap.release()

    with SessionLocal() as s:
        v = Video(orig_name=orig_name, stored_path=stored_path, width=W, height=H, fps=fps, duration_sec=duration)
        s.add(v); s.commit(); s.refresh(v)

    preview_path = _first_frame_png_fs(stored_path)
    os.makedirs("static", exist_ok=True)
    extract_first_frame(stored_path, preview_path)

    return RedirectResponse(url=f"/video/{v.id}", status_code=302)

@app.get("/video/{video_id}", response_class=HTMLResponse)
def video_page(request: Request, video_id: int):
    with SessionLocal() as s:
        v = s.get(Video, video_id)
        zones = s.query(Zone).filter(Zone.video_id==video_id).all()
        analyses = s.query(Analysis).filter(Analysis.video_id==video_id).order_by(Analysis.created_at.desc()).all()
    if not v:
        return HTMLResponse("Video not found", status_code=404)
    preview_png = _first_frame_png_url(v.stored_path)
    return templates.TemplateResponse("video.html", {
        "request": request, "v": v, "zones": zones, "analyses": analyses, "preview_png": preview_png
    })

@app.post("/video/{video_id}/zones/save")
async def save_zones(video_id: int, data: str = Form(...)):
    payload = json.loads(data)
    tables = payload.get("tables", [])
    with SessionLocal() as s:
        v = s.get(Video, video_id)
        if not v:
            return JSONResponse({"ok": False, "error": "video not found"}, status_code=404)
        s.query(Zone).filter(Zone.video_id==video_id).delete()
        for t in tables:
            z = Zone(video_id=video_id, table_id=t["id"], polygon_json=json.dumps(t["polygon"]))
            s.add(z)
        s.commit()
    return JSONResponse({"ok": True})

@app.post("/video/{video_id}/zones/auto")
async def auto_detect_zones(video_id: int):
    with SessionLocal() as s:
        v = s.get(Video, video_id)
    if not v:
        return JSONResponse({"ok": False, "error": "video not found"}, status_code=404)
    zones = auto_zones(v.stored_path)
    return JSONResponse({"ok": True, "zones": zones})

@app.post("/video/{video_id}/analyze")
async def analyze_video(video_id: int,
                        stride: int = Form(3),
                        imgsz: int = Form(640),
                        conf: float = Form(0.35),
                        render_video: int = Form(0)):
    with SessionLocal() as s:
        s.query(Analysis).filter(Analysis.video_id==video_id).delete()
        a = Analysis(video_id=video_id, status="running", message="processing")
        s.add(a); s.commit()

    t = threading.Thread(
        target=_run_analysis,
        args=(video_id, stride, imgsz, conf, bool(render_video)),
        daemon=True
    )
    t.start()
    return JSONResponse({"ok": True})

@app.get("/video/{video_id}/status")
def get_status(video_id: int):
    with SessionLocal() as s:
        a = s.query(Analysis).filter(Analysis.video_id==video_id)\
             .order_by(Analysis.created_at.desc()).first()
        if not a:
            return {"status": "none"}
        payload = {"status": a.status, "message": a.message or ""}
        if a.status == "done":
            payload.update({
                "events_csv": a.events_csv,
                "summary_csv": a.summary_csv,
                "video_out": a.video_out
            })
        if a.status == "error":
            payload["error"] = a.message
        return payload

@app.get("/download")
def download(path: str):
    return FileResponse(path, filename=os.path.basename(path))