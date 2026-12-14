"""Nhan dien giong noi bang model Whisper co san (faster-whisper) - chay offline tren laptop.

Tuy chon: pip install faster-whisper   (lan dau chay se tu tai model ve, can Internet).
Dung bien moi truong WHISPER_MODEL de doi kich co: tiny | base | small (mac dinh) | medium.
"""
import os
import threading

import numpy as np

_model = None
_lock = threading.Lock()

# Goi y tu khoa de Whisper uu tien tu lenh thay vi cau van tu do
PROMPT = "tiến, lùi, trái, phải, dừng, quay trái, quay phải, tránh vật cản"


def available() -> bool:
    try:
        import faster_whisper  # noqa: F401
        return True
    except ImportError:
        return False


def _get_model():
    global _model
    with _lock:
        if _model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as e:
                raise RuntimeError("Chua cai faster-whisper. Chay: pip install faster-whisper") from e
            _model = WhisperModel(os.getenv("WHISPER_MODEL", "small"), device="cpu", compute_type="int8")
        return _model


def transcribe(samples: np.ndarray) -> str:
    """samples: float32 mono 16 kHz trong [-1, 1] -> van ban tieng Viet."""
    segs, _ = _get_model().transcribe(samples.astype(np.float32), language="vi", initial_prompt=PROMPT,
                                      beam_size=1, vad_filter=True, condition_on_previous_text=False)
    return " ".join(s.text.strip() for s in segs).strip()
