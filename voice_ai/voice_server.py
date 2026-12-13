"""May chu AI Giong Noi (HTTPS) cho xe_do_line: thu am tu dien thoai, train & du doan -> gui lenh ESP32."""
import datetime
import ipaddress
import json
import os
import socket
import sys
import time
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
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from features import extract_features, load_wav_16k, save_wav_16k
from nlp_voice import parse_vietnamese_command
from train_voice import COMMANDS, train_from_dataset

DATASET_DIR = BASE_DIR / "dataset"
MODEL_PATH = BASE_DIR / "voice_model.joblib"
REPORT_PATH = BASE_DIR / "report.json"
CERT_PATH = BASE_DIR / "cert.pem"
KEY_PATH = BASE_DIR / "key.pem"
CONFIG_PATH = BASE_DIR / "car_config.json"

LABEL_MAP = {
    "tien": ("c", "f", 1500, "Tiến thẳng"),
    "lui": ("c", "b", 1200, "Lùi lại"),
    "trai": ("c", "l", 550, "Quay trái"),
    "phai": ("c", "r", 550, "Quay phải"),
    "dung": ("c", "s", 0, "Dừng xe"),
    "ne": ("m", "ne", 0, "Tự chạy & tránh vật cản"),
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


def _load_car_ip() -> str:
    if CONFIG_PATH.exists():
        try:
            return json.loads(CONFIG_PATH.read_text(encoding="utf-8")).get("esp32_ip", "192.168.1.50")
        except Exception:
            pass
    return "192.168.1.50"


class State:
    esp32_ip: str = _load_car_ip()
    model_bundle = None
    report = None


state = State()
if MODEL_PATH.exists():
    state.model_bundle = joblib.load(MODEL_PATH)
if REPORT_PATH.exists():
    state.report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))

app = FastAPI(title="Xe Do Line - Voice AI Server")


def send_to_esp32(kind: str, val: str, duration_ms: int = 600):
    ip = state.esp32_ip.strip()
    if not ip:
        return False, "Chua nhap IP cua ESP32"
    if kind == "c":
        url = f"http://{ip}/c?x={val}&t={duration_ms}"
    elif kind == "m":
        url = f"http://{ip}/m?x={val}"
    elif kind == "v":
        url = f"http://{ip}/v?x={val}"
    else:
        return False, "Lenh khong hop le"
    try:
        r = requests.get(url, timeout=1.2)
        return r.status_code == 200, f"HTTP {r.status_code}"
    except Exception as e:
        return False, f"Khong ket noi duoc ESP32 ({ip}): {e}"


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
    CONFIG_PATH.write_text(json.dumps({"esp32_ip": ip}), encoding="utf-8")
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
    feat = extract_features(samples).reshape(1, -1)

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

    if label == "noise":
        return {"ok": True, "label": "noise", "confidence": round(conf, 3), "executed": False, "desc": "Nhiễu nền (bỏ qua)", "top3": top3}
    if conf < threshold:
        return {"ok": True, "label": label, "confidence": round(conf, 3), "executed": False, "desc": f"Chưa chắc chắn ({conf*100:.0f}% < {threshold*100:.0f}%)", "top3": top3}

    kind, val, dur, desc = LABEL_MAP[label]
    if kind == "c" and val in ("f", "b") and continuous:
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


@app.post("/api/voice_text")
def api_voice_text(req: VoiceTextReq):
    parsed = parse_vietnamese_command(req.text)
    if not parsed:
        return {"ok": False, "error": f"Không hiểu lệnh: '{req.text}'"}
    dur = parsed["duration_ms"]
    if parsed["kind"] == "c" and parsed["val"] in ("f", "b") and req.continuous:
        dur = 0
    ok, msg = send_to_esp32(parsed["kind"], parsed["val"], dur)
    return {"ok": ok, "parsed": parsed, "car_msg": msg}


if __name__ == "__main__":
    lan_ip = get_lan_ip()
    ensure_ssl_cert(lan_ip)
    port = int(os.getenv("VOICE_PORT", "8443"))
    print("=" * 60)
    print(f"MO TREN DIEN THOAI: https://{lan_ip}:{port}")
    print("(Neu trinh duyet bao ket noi khong rieng tu -> bam Nang cao / Tiep tuc)")
    print("=" * 60)
    uvicorn.run(app, host="0.0.0.0", port=port, ssl_keyfile=str(KEY_PATH), ssl_certfile=str(CERT_PATH))
