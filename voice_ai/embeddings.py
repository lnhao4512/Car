"""Dac trung giong noi tu model nhung (speech embedding) da huan luyen san: mel-spectrogram + embedding (ONNX).

Hai file ONNX nho (~2.4 MB, tu du an openWakeWord, Apache-2.0) duoc tu tai ve thu muc models/ o lan dau.
Model nhung 96 chieu moi ~80 ms am thanh; ta gop (mean + max) tren 1.2 giay -> vector 192 chieu.
Thu nghiem tren du lieu cua xe: chinh xac khi am thanh bi meo (nhanh/cham/on/nho) 0.96 so voi 0.81 cua MFCC tu viet.
"""
import threading
from pathlib import Path

import numpy as np
import requests

from features import align_and_pad, extract_features

MODELS_DIR = Path(__file__).resolve().parent / "models"
BASE_URL = "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1"
FILES = ("melspectrogram.onnx", "embedding_model.onnx")
WINDOW, STEP = 76, 8          # 76 khung mel (~0.76 s) moi lan nhung, truot 8 khung

_lock = threading.Lock()
_sessions = None


def available() -> bool:
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return all((MODELS_DIR / f).exists() for f in FILES)


def ensure_models(log=print) -> bool:
    """Tai model neu thieu. Khong nem loi: that bai chi tra ve False (huan luyen se quay ve MFCC)."""
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        log("[voice] Chua cai onnxruntime (pip install onnxruntime): dung dac trung MFCC.")
        return False
    try:
        MODELS_DIR.mkdir(exist_ok=True)
        for f in FILES:
            if not (MODELS_DIR / f).exists():
                log(f"[voice] Dang tai model giong noi {f} ...")
                r = requests.get(f"{BASE_URL}/{f}", timeout=120)
                r.raise_for_status()
                (MODELS_DIR / f).write_bytes(r.content)
        return True
    except Exception as e:
        log(f"[voice] Khong tai duoc model nhung giong noi ({e}): dung dac trung MFCC.")
        return False


def _load():
    global _sessions
    with _lock:
        if _sessions is None:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            mk = lambda f: ort.InferenceSession(str(MODELS_DIR / f), opts, providers=["CPUExecutionProvider"])
            _sessions = (mk(FILES[0]), mk(FILES[1]))
        return _sessions


def embed_clip(samples: np.ndarray) -> np.ndarray:
    """samples: float32 mono 16 kHz -> (so_cua_so, 96). Tu can giua + chuan hoa bien do nhu MFCC."""
    mel, emb = _load()
    seg, *_ = align_and_pad(samples)
    x = (np.clip(seg, -1.0, 1.0) * 32767.0).astype(np.float32)[None, :]
    spec = np.squeeze(mel.run(None, {"input": x})[0]) / 10.0 + 2.0          # (khung, 32)
    n = max(1, (spec.shape[0] - WINDOW) // STEP + 1)
    win = np.stack([spec[i * STEP:i * STEP + WINDOW] for i in range(n)])[..., None].astype(np.float32)
    return np.squeeze(emb.run(None, {"input_1": win})[0]).reshape(n, 96)


def pooled_features(samples: np.ndarray) -> np.ndarray:
    e = embed_clip(samples)
    return np.concatenate([e.mean(axis=0), e.max(axis=0)]).astype(np.float32)


def extract(samples: np.ndarray, kind: str = "mfcc") -> np.ndarray:
    """kind: 'mfcc' (99 chieu, tu viet) hoac 'emb' (192 chieu, model nhung)."""
    if kind == "emb":
        return pooled_features(samples)
    return extract_features(samples)
