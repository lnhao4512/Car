"""May chu AI Giong Noi (HTTPS) cho xe_do_line: thu am tu dien thoai, train & du doan -> gui lenh ESP32."""
import asyncio
import datetime
import ipaddress
import json
import logging
import os
import socket
import sys
import threading
import time
from collections import deque
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import joblib
import requests
import uvicorn
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import asr_whisper
import embeddings
import navigation as nav
import vision_assets
from features import has_speech, load_wav_16k, save_wav_16k
from nlp_voice import parse_vietnamese_command
from train_voice import COMMANDS, train_from_dataset

DATASET_DIR = BASE_DIR / "dataset"
MODEL_PATH = BASE_DIR / "voice_model.joblib"
REPORT_PATH = BASE_DIR / "report.json"
CERT_PATH = BASE_DIR / "cert.pem"
KEY_PATH = BASE_DIR / "key.pem"
CONFIG_PATH = BASE_DIR / "car_config.json"
CUSTOM_PATH = BASE_DIR / "custom_objects.json"

NO_SPEECH = "Chưa nghe thấy tiếng nói, xe không chạy"
LABEL_MAP = {
    "tien": ("c", "f", 1500, "Tiến thẳng"),
    "lui": ("c", "b", 1200, "Lùi lại"),
    "trai": ("c", "l", 550, "Quay trái"),
    "phai": ("c", "r", 550, "Quay phải"),
    "dung": ("c", "s", 0, "Dừng xe"),
    "ne": ("m", "ne", 0, "Tự chạy & tránh vật cản"),
    "tien_trai": ("c", "q", 1500, "Tiến rẽ trái"),
    "tien_phai": ("c", "e", 1500, "Tiến rẽ phải"),
}


def get_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def ensure_ssl_cert(lan_ip: str):
    """Tao chung chi SSL tu ky de Micro dien thoai (getUserMedia) hoat dong qua Wi-Fi."""
    if CERT_PATH.exists() and KEY_PATH.exists():
        return
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "PathFinder-VoiceAI")])
    sans = [
        x509.DNSName("localhost"),
        x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
    ]
    try:
        sans.append(x509.IPAddress(ipaddress.ip_address(lan_ip)))
    except ValueError:
        pass
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=365))
        .add_extension(x509.SubjectAlternativeName(sans), critical=False)
        .sign(key, hashes.SHA256())
    )
    KEY_PATH.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.NoEncryption(),
        )
    )
    CERT_PATH.write_bytes(cert.public_bytes(serialization.Encoding.PEM))


def _load_config() -> dict:
    if CONFIG_PATH.exists():
        try:
            return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def _save_config(**updates):
    cfg = _load_config()
    cfg.update(updates)
    CONFIG_PATH.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


class State:
    _cfg = _load_config()
    esp32_ip: str = _cfg.get("esp32_ip", "192.168.1.50")
    cal: dict = {**nav.DEFAULT_CAL, **_cfg.get("cal", {})}
    cell_cm: float = float(_cfg.get("cell_cm", 20))
    model_bundle = None
    report = None
    last_voice: dict = None
    vision: dict = {"ts": 0, "objects": []}
    frame: bytes = b""              # khung hinh JPEG moi nhat tu camera dien thoai
    frame_ts: float = 0.0
    frame_seq: int = 0
    frame_src: tuple = ("", 0)       # (phien phat, so thu tu) cua khung moi nhat
    frame_cond = None               # asyncio.Condition, tao khi co khung dau tien
    telemetry: dict = {"online": False}
    history = deque(maxlen=120)      # (ts, g, t, p) cho do thi dashboard
    events = deque(maxlen=60)        # nhat ky lenh gui xe
    lock = threading.Lock()


state = State()
runner = nav.PathRunner(lambda k, v, d: send_to_esp32(k, v, d, source="path"), cal=state.cal)
if MODEL_PATH.exists():
    state.model_bundle = joblib.load(MODEL_PATH)
if REPORT_PATH.exists():
    state.report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))

app = FastAPI(title="Xe Do Line - Voice AI Server")
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")


def send_to_esp32(kind: str, val: str, duration_ms: int = 600, source: str = "manual"):
    ip = state.esp32_ip.strip()
    if not ip:
        return False, "Chua nhap IP cua ESP32"
    if kind == "c":
        url = f"http://{ip}/c?x={val}&t={duration_ms}"
    elif kind == "m":
        url = f"http://{ip}/m?x={val}"
    elif kind == "v":
        url = f"http://{ip}/v?x={val}"
    elif kind == "a":
        url = f"http://{ip}/a?x={val}"
    else:
        return False, "Lenh khong hop le"
    try:
        r = requests.get(url, timeout=1.2)
        ok, msg = r.status_code == 200, f"HTTP {r.status_code}"
    except Exception as e:
        ok, msg = False, f"Khong ket noi duoc ESP32 ({ip}): {e}"
    state.events.appendleft({"ts": time.time(), "kind": kind, "val": val, "ms": duration_ms,
                             "source": source, "ok": ok})
    return ok, msg


def _poll_telemetry():
    """Luong nen: hoi /status cua ESP32 moi ~1 giay de dashboard hien thi so lieu."""
    while True:
        ip = state.esp32_ip.strip()
        if ip:
            try:
                d = requests.get(f"http://{ip}/status", timeout=1.5).json()
                d["online"] = True
                d["ts"] = time.time()
                state.telemetry = d
                state.history.append((d["ts"], d.get("g"), d.get("t"), d.get("p")))
            except Exception:
                state.telemetry = {"online": False, "ts": time.time()}
        time.sleep(1.0)


def _dataset_counts():
    counts = {}
    for lbl in COMMANDS:
        d = DATASET_DIR / lbl
        counts[lbl] = len(list(d.glob("*.wav"))) if d.exists() else 0
    return counts


class CarIpReq(BaseModel):
    esp32_ip: str


class CarCmdReq(BaseModel):
    kind: str
    val: str
    duration_ms: int = 600


class VoiceTextReq(BaseModel):
    text: str
    continuous: bool = False


@app.get("/")
def index():
    html_file = BASE_DIR / "static" / "index.html"
    return HTMLResponse(html_file.read_text(encoding="utf-8"))


@app.get("/api/status")
def api_status():
    return {
        "esp32_ip": state.esp32_ip,
        "counts": _dataset_counts(),
        "model_loaded": state.model_bundle is not None,
        "model_name": state.model_bundle.get("model_name") if state.model_bundle else None,
        "report": state.report,
    }


@app.post("/api/set_car")
def api_set_car(req: CarIpReq):
    ip = req.esp32_ip.strip()
    state.esp32_ip = ip
    _save_config(esp32_ip=ip)
    try:
        r = requests.get(f"http://{ip}/ping", timeout=1.5)
        return {"ok": r.status_code == 200, "esp32_ip": ip, "reply": r.text}
    except Exception as e:
        return {"ok": False, "esp32_ip": ip, "error": str(e)}


@app.post("/api/car_cmd")
def api_car_cmd(req: CarCmdReq):
    ok, msg = send_to_esp32(req.kind, req.val, req.duration_ms)
    return {"ok": ok, "detail": msg}


@app.post("/api/collect")
async def api_collect(label: str = Form(...), file: UploadFile = File(...)):
    if label not in COMMANDS:
        raise HTTPException(400, f"Nhan khong hop le: {label}")
    raw = await file.read()
    samples = load_wav_16k(raw)
    out_dir = DATASET_DIR / label
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{label}_{int(time.time() * 1000)}.wav"
    save_wav_16k(out_path, samples)
    return {"ok": True, "saved": out_path.name, "counts": _dataset_counts()}


@app.post("/api/train")
def api_train():
    try:
        report = train_from_dataset(DATASET_DIR, MODEL_PATH, REPORT_PATH)
        state.model_bundle = joblib.load(MODEL_PATH)
        state.report = report
        return {"ok": True, "report": report}
    except ValueError as e:
        return {"ok": False, "error": str(e)}


@app.post("/api/predict_audio")
async def api_predict_audio(
    file: UploadFile = File(...),
    continuous: bool = Form(False),
    threshold: float = Form(0.45),
):
    if state.model_bundle is None:
        return {"ok": False, "error": "Chua co mo hinh AI! Hay thu am va bam Huan luyen truoc."}

    raw = await file.read()
    samples = load_wav_16k(raw)
    if not has_speech(samples):     # im lang / cham nham nut: khong duoc doan ra lenh
        return {"ok": True, "label": "noise", "confidence": 0.0, "executed": False, "desc": NO_SPEECH, "top3": []}
    kind = state.model_bundle.get("feature", "mfcc")      # model cu (khong co khoa nay) dung MFCC
    if kind == "emb" and not embeddings.ensure_models():
        return {"ok": False, "error": "Thieu model nhung giong noi (can Internet 1 lan hoac cai onnxruntime). Xem terminal server."}
    feat = embeddings.extract(samples, kind).reshape(1, -1)

    clf = state.model_bundle["model"]
    probs = clf.predict_proba(feat)[0]
    classes = clf.classes_
    best_i = int(probs.argmax())
    label = str(classes[best_i])
    conf = float(probs[best_i])
    top3 = sorted(
        [{"label": str(c), "prob": round(float(p), 3)} for c, p in zip(classes, probs)],
        key=lambda d: d["prob"],
        reverse=True,
    )[:3]

    state.last_voice = {"ts": time.time(), "source": "ai", "label": label, "confidence": round(conf, 3), "top3": top3}
    if label == "noise":
        return {"ok": True, "label": "noise", "confidence": round(conf, 3), "executed": False, "desc": "Nhiễu nền (bỏ qua)", "top3": top3}
    if conf < threshold:
        return {"ok": True, "label": label, "confidence": round(conf, 3), "executed": False, "desc": f"Chưa chắc chắn ({conf*100:.0f}% < {threshold*100:.0f}%)", "top3": top3}

    kind, val, dur, desc = LABEL_MAP[label]
    if kind == "c" and val in ("f", "b", "q", "e") and continuous:
        dur = 0
    ok, msg = send_to_esp32(kind, val, dur)
    return {
        "ok": True,
        "label": label,
        "confidence": round(conf, 3),
        "executed": ok,
        "desc": desc,
        "car_msg": msg,
        "top3": top3,
    }


def _run_text_command(text: str, continuous: bool, source: str):
    parsed = parse_vietnamese_command(text)
    state.last_voice = {"ts": time.time(), "source": source, "text": text,
                        "label": parsed["desc"] if parsed else "(không hiểu)"}
    if not parsed:
        return {"ok": False, "text": text, "error": f"Không hiểu lệnh: '{text}'"}
    dur = parsed["duration_ms"]
    if parsed["kind"] == "c" and parsed["val"] in ("f", "b", "q", "e") and continuous:
        dur = 0
    ok, msg = send_to_esp32(parsed["kind"], parsed["val"], dur, source=source)
    return {"ok": ok, "text": text, "parsed": parsed, "car_msg": msg}


@app.post("/api/transcribe_audio")
async def api_transcribe_audio(file: UploadFile = File(...), continuous: bool = Form(False)):
    """Ghi am -> Whisper (model co san) -> phan tich cau tieng Viet -> gui xe."""
    raw = await file.read()
    samples = load_wav_16k(raw)
    if not has_speech(samples):
        return {"ok": False, "error": NO_SPEECH}
    try:
        text = await run_in_threadpool(asr_whisper.transcribe, samples)
    except RuntimeError as e:
        return {"ok": False, "error": str(e)}
    return _run_text_command(text, continuous, "whisper")


@app.post("/api/voice_text")
def api_voice_text(req: VoiceTextReq):
    parsed = parse_vietnamese_command(req.text)
    if not parsed:
        state.last_voice = {"ts": time.time(), "source": "speech", "text": req.text, "label": "(không hiểu)"}
        return {"ok": False, "error": f"Không hiểu lệnh: '{req.text}'"}
    state.last_voice = {"ts": time.time(), "source": "speech", "text": req.text, "label": parsed["desc"]}
    dur = parsed["duration_ms"]
    if parsed["kind"] == "c" and parsed["val"] in ("f", "b", "q", "e") and req.continuous:
        dur = 0
    ok, msg = send_to_esp32(parsed["kind"], parsed["val"], dur)
    return {"ok": ok, "parsed": parsed, "car_msg": msg}


class MapReq(BaseModel):
    grid: list[list[int]] = Field(..., description="0 = trong, 1 = vat can")
    start: list[int]
    goal: list[int]
    heading: int = 0                 # 0=Bac(len) 1=Dong 2=Nam 3=Tay
    safety: int = Field(1, ge=0, le=3)
    cell_cm: float = Field(20, gt=1, le=200)


class PathReq(BaseModel):
    points_cm: list[list[float]]     # (x, y) cm, y huong xuong nhu canvas
    heading_deg: float = 0


class CalReq(BaseModel):
    cm_per_s: float | None = Field(None, gt=1, le=200)
    ms_per_deg: float | None = Field(None, gt=0.5, le=50)          # quay phai
    ms_per_deg_left: float | None = Field(None, gt=0.5, le=50)     # quay trai
    settle_ms: int | None = Field(None, ge=0, le=2000)


class CalTestReq(BaseModel):
    kind: str                        # "fwd" | "turn" (phai) | "turn_l" (trai)
    ms: int = Field(1000, ge=100, le=6000)


def _public_cmds(cmds):
    return [{k: c[k] for k in ("val", "ms", "desc")} for c in cmds]


def _build_map_plan(req: MapReq):
    rows = len(req.grid)
    if not (1 <= rows <= 60) or not all(len(r) == len(req.grid[0]) for r in req.grid) or not (1 <= len(req.grid[0]) <= 60):
        raise HTTPException(400, "Ban do phai la luoi chu nhat, toi da 60x60")
    if len(req.start) != 2 or len(req.goal) != 2:
        raise HTTPException(400, "start/goal phai la [hang, cot]")
    grid = [[1 if v else 0 for v in r] for r in req.grid]
    try:
        plan = nav.plan_grid(grid, tuple(req.start), tuple(req.goal), req.heading, req.cell_cm,
                             state.cal, safety=req.safety)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if plan is not None:
        if plan["near_cells"]:
            plan["warning"] = (f"Có {plan['near_cells']} ô đi sát vật cản (trong vùng an toàn {req.safety} ô) "
                               "vì không có đường vòng nào ngắn hơn.")
        return plan
    raise HTTPException(422, "Không có đường đi từ điểm xuất phát tới đích: vật cản đã chắn kín.")


def _plan_response(plan):
    cmds = plan["commands"]
    return {"ok": True, "cells": plan["cells"], "commands": _public_cmds(cmds),
            "est_seconds": round(nav.estimate_total_s(cmds, state.cal), 1), "warning": plan.get("warning")}


def _start_runner(cmds, pose, kind):
    runner.cal = state.cal
    try:
        runner.start(cmds, pose, kind)
    except RuntimeError as e:
        raise HTTPException(409, str(e))


@app.get("/dashboard")
def dashboard_page():
    return HTMLResponse((BASE_DIR / "static" / "dashboard.html").read_text(encoding="utf-8"))


class VisionReq(BaseModel):
    objects: list[dict] = Field(default_factory=list, max_length=50)


class CustomObjectsReq(BaseModel):
    samples: dict[str, list[list[float]]] = Field(default_factory=dict)   # ten vat -> cac vector dac trung anh


@app.get("/api/vision/custom")
def api_custom_get():
    if CUSTOM_PATH.exists():
        try:
            return {"samples": json.loads(CUSTOM_PATH.read_text(encoding="utf-8"))}
        except Exception:
            pass
    return {"samples": {}}


@app.post("/api/vision/custom")
def api_custom_save(req: CustomObjectsReq):
    if len(req.samples) > 30:
        raise HTTPException(400, "Toi da 30 vat")
    clean = {}
    for name, vecs in req.samples.items():
        name = name.strip()[:40]
        if not name or not vecs:
            continue
        if len(vecs) > 300 or any(len(v) != len(vecs[0]) or not (8 <= len(v) <= 4096) for v in vecs):
            raise HTTPException(400, f"Du lieu khong hop le cho '{name}'")
        clean[name] = [[round(x, 4) for x in v] for v in vecs]
    CUSTOM_PATH.write_text(json.dumps(clean), encoding="utf-8")
    return {"ok": True, "counts": {k: len(v) for k, v in clean.items()}}


MAX_FRAME_BYTES = 1_500_000


@app.post("/api/camera/frame")
async def api_camera_frame(request: Request):
    """Dien thoai day tung khung JPEG (da ve san khung nhan dien) len de dashboard xem truc tiep."""
    data = await request.body()
    if not data or len(data) > MAX_FRAME_BYTES or data[:3] != b"\xff\xd8\xff":
        raise HTTPException(400, "Can mot anh JPEG hop le (toi da 1.5 MB)")
    src = (request.headers.get("x-stream", ""), request.headers.get("x-seq", ""))
    if src[0] and src[1].isdigit():
        # Dien thoai gui song song nhieu khung: khung den tre hon khung moi hon thi bo, tranh hinh giat lui
        src = (src[0], int(src[1]))
        if src[0] == state.frame_src[0] and src[1] <= state.frame_src[1]:
            return {"ok": True, "dropped": True}
        state.frame_src = src
    if state.frame_cond is None:
        state.frame_cond = asyncio.Condition()
    async with state.frame_cond:
        state.frame, state.frame_ts, state.frame_seq = data, time.time(), state.frame_seq + 1
        state.frame_cond.notify_all()
    return {"ok": True}


@app.get("/api/camera/frame.jpg")
def api_camera_frame_jpg():
    if not state.frame:
        raise HTTPException(404, "Chua co khung hinh")
    return Response(state.frame, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/camera/stream")
async def api_camera_stream(request: Request):
    """MJPEG: dung truc tiep trong the <img src="/api/camera/stream">."""
    if state.frame_cond is None:
        state.frame_cond = asyncio.Condition()

    async def gen():
        seen = 0
        yield b"--frame\r\n"
        while not await request.is_disconnected():
            async with state.frame_cond:
                try:
                    await asyncio.wait_for(state.frame_cond.wait_for(lambda: state.frame_seq != seen), 5)
                except asyncio.TimeoutError:
                    continue
                seen, data = state.frame_seq, state.frame
            # Gui dau ngan cach ngay sau anh: trinh duyet chi ve anh khi thay dau ngan cach ke tiep
            yield (b"Content-Type: image/jpeg\r\nContent-Length: " + str(len(data)).encode()
                   + b"\r\n\r\n" + data + b"\r\n--frame\r\n")

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-store"})


@app.get("/camera")
def camera_page():
    return HTMLResponse((BASE_DIR / "static" / "camera.html").read_text(encoding="utf-8"))


@app.get("/api/vision/assets")
def api_vision_assets():
    return {"ready": vision_assets.is_ready()}


@app.post("/api/vision/report")
def api_vision_report(req: VisionReq):
    objs = [{"label": str(o.get("label", ""))[:40], "vi": str(o.get("vi", ""))[:40],
             "score": float(o.get("score", 0) or 0)} for o in req.objects]
    state.vision = {"ts": time.time(), "objects": objs}
    return {"ok": True}


@app.get("/map")
def map_page():
    return HTMLResponse((BASE_DIR / "static" / "map.html").read_text(encoding="utf-8"))


@app.get("/api/telemetry")
def api_telemetry():
    rep = state.report or {}
    best = rep.get("best_model")
    return {
        "esp32_ip": state.esp32_ip,
        "car": state.telemetry,
        "history": [list(h) for h in state.history],
        "events": list(state.events)[:25],
        "voice": state.last_voice,
        "vision": state.vision,
        "camera_seq": state.frame_seq,
        "camera_age": (time.time() - state.frame_ts) if state.frame_ts else None,
        "nav": runner.status(),
        "model": {"loaded": state.model_bundle is not None, "name": best,
                  "accuracy": (rep.get("models", {}).get(best, {}) or {}).get("accuracy") if best else None,
                  "counts": _dataset_counts()},
        "server_ts": time.time(),
    }


@app.get("/api/nav/config")
def api_nav_config():
    return {"cal": state.cal, "cell_cm": state.cell_cm}


@app.post("/api/nav/calibration")
def api_calibration(req: CalReq):
    upd = {k: v for k, v in req.model_dump().items() if v is not None}
    state.cal = {**state.cal, **upd}
    _save_config(cal=state.cal)
    return {"ok": True, "cal": state.cal}


@app.post("/api/nav/calibrate_test")
def api_calibrate_test(req: CalTestReq):
    """Chay thu 1 lenh de nguoi dung do quang duong / goc quay that, roi nhap lai de tinh he so."""
    if runner.status()["running"]:
        raise HTTPException(409, "Xe dang chay lo trinh")
    val = {"fwd": "f", "turn": "r", "turn_l": "l"}.get(req.kind)
    if not val:
        raise HTTPException(400, "kind phai la fwd, turn hoac turn_l")
    ok, msg = send_to_esp32("c", val, req.ms + 1 if req.ms == 600 else req.ms, source="calib")
    return {"ok": ok, "detail": msg}


@app.post("/api/map/plan")
def api_map_plan(req: MapReq):
    return _plan_response(_build_map_plan(req))


@app.post("/api/map/run")
def api_map_run(req: MapReq):
    plan = _build_map_plan(req)
    _start_runner(plan["commands"], {"x": 0.0, "y": 0.0, "heading": req.heading * 90.0}, "grid")
    return _plan_response(plan)


def _build_path_plan(req: PathReq):
    if not (2 <= len(req.points_cm) <= 5000) or any(len(p) != 2 for p in req.points_cm):
        raise HTTPException(400, "Can it nhat 2 diem (x, y)")
    steps = nav.polyline_to_steps([tuple(p) for p in req.points_cm], req.heading_deg)
    cmds = nav.steps_to_commands(steps, state.cal)
    if not cmds:
        raise HTTPException(422, "Duong ve qua ngan")
    return cmds


@app.post("/api/path/plan")
def api_path_plan(req: PathReq):
    cmds = _build_path_plan(req)
    return {"ok": True, "commands": _public_cmds(cmds), "est_seconds": round(nav.estimate_total_s(cmds, state.cal), 1)}


@app.post("/api/path/run")
def api_path_run(req: PathReq):
    cmds = _build_path_plan(req)
    _start_runner(cmds, {"x": 0.0, "y": 0.0, "heading": req.heading_deg}, "path")
    return {"ok": True, "commands": _public_cmds(cmds), "est_seconds": round(nav.estimate_total_s(cmds, state.cal), 1)}


@app.post("/api/nav/stop")
def api_nav_stop():
    runner.stop()
    return {"ok": True}


class _SkipFrameLog(logging.Filter):
    """Khong in log cho tung khung hinh (~30 dong/giay lam cham server)."""
    def filter(self, record):
        return "POST /api/camera/frame " not in record.getMessage()


if __name__ == "__main__":
    logging.getLogger("uvicorn.access").addFilter(_SkipFrameLog())
    lan_ip = get_lan_ip()
    ensure_ssl_cert(lan_ip)
    port = int(os.getenv("VOICE_PORT", "8443"))
    threading.Thread(target=_poll_telemetry, daemon=True).start()
    threading.Thread(target=embeddings.ensure_models, daemon=True).start()
    if not vision_assets.is_ready():
        vision_assets.ensure_assets()
    print("=" * 60)
    print(f"MO TREN DIEN THOAI: https://{lan_ip}:{port}")
    print(f"Dashboard: https://{lan_ip}:{port}/dashboard   |   Ban do: https://{lan_ip}:{port}/map   |   Camera: https://{lan_ip}:{port}/camera")
    print("(Neu trinh duyet bao ket noi khong rieng tu -> bam Nang cao / Tiep tuc)")
    print("=" * 60)
    uvicorn.run(app, host="0.0.0.0", port=port, ssl_keyfile=str(KEY_PATH), ssl_certfile=str(CERT_PATH))
