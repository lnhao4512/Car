"""Trich xuat dac trung am thanh MFCC + Delta + Spectral bang NumPy/SciPy (khong can librosa)."""
import io
import wave
from math import gcd

import numpy as np
from scipy.fft import dct
from scipy.signal import resample_poly

SAMPLE_RATE = 16000
CLIP_SAMPLES = int(SAMPLE_RATE * 1.2)  # Cua so chuan 1.2 giay = 19.200 mau
N_FFT = 512
WIN_LEN = 400   # 25 ms
HOP_LEN = 160   # 10 ms
N_MELS = 26
N_MFCC = 13


def _hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _build_mel_filterbank(sr=SAMPLE_RATE, n_fft=N_FFT, n_mels=N_MELS, fmin=80.0, fmax=7600.0):
    mel_pts = np.linspace(_hz_to_mel(fmin), _hz_to_mel(min(fmax, sr / 2.0)), n_mels + 2)
    hz_pts = _mel_to_hz(mel_pts)
    bins = np.floor((n_fft + 1) * hz_pts / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center > left:
            fb[m - 1, left:center] = (np.arange(left, center) - left) / (center - left)
        if right > center:
            fb[m - 1, center:right] = (right - np.arange(center, right)) / (right - center)
    return fb


_MEL_FB = _build_mel_filterbank()
_HAMMING = np.hamming(WIN_LEN).astype(np.float32)
_FREQS = np.linspace(0.0, SAMPLE_RATE / 2.0, N_FFT // 2 + 1, dtype=np.float32)


def load_wav_16k(source) -> np.ndarray:
    """Doc file .wav (duong dan hoac bytes) -> mang float32 [-1, 1] o tan so 16 kHz."""
    if isinstance(source, (bytes, bytearray)):
        fobj = io.BytesIO(source)
    else:
        fobj = open(source, "rb")

    with fobj:
        with wave.open(fobj, "rb") as wf:
            n_ch = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())

    if sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Khong ho tro sampwidth={sampwidth}")

    if n_ch > 1:
        data = data.reshape(-1, n_ch).mean(axis=1)

    if sr != SAMPLE_RATE and len(data) > 0:
        g = gcd(int(sr), SAMPLE_RATE)
        data = resample_poly(data, SAMPLE_RATE // g, int(sr) // g).astype(np.float32)

    return data


def save_wav_16k(path, samples: np.ndarray):
    """Luu mang float32 [-1, 1] thanh file WAV 16kHz mono 16-bit PCM."""
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())


MIN_RECORD_S = 0.35          # ghi ngan hon: chua kip noi
MIN_SPEECH_RMS = 0.012       # tieng noi that cua bo mau: 0.036 - 0.44
MIN_SPEECH_S = 0.10          # tong thoi gian co tieng


def has_speech(samples: np.ndarray) -> bool:
    """False neu doan ghi qua ngan hoac khong co tieng noi.

    Can thiet vi align_and_pad khuech dai moi doan len muc toi da: 0.2 giay tieng nen se bi mo hinh doan thanh "tien".
    """
    if len(samples) < MIN_RECORD_S * SAMPLE_RATE:
        return False
    n = int(0.02 * SAMPLE_RATE)
    sig = samples - np.mean(samples)
    rms = np.sqrt(np.mean(sig[: len(sig) // n * n].reshape(-1, n) ** 2, axis=1))
    level = max(MIN_SPEECH_RMS, 0.15 * float(np.percentile(rms, 98)))
    return float(np.sum(rms > level)) * 0.02 >= MIN_SPEECH_S


def align_and_pad(samples: np.ndarray, target_len=CLIP_SAMPLES):
    """Can giua doan am thanh co nang luong cao nhat va tra ve (aligned_norm, raw_rms_mean, raw_rms_max)."""
    if len(samples) == 0:
        return np.zeros(target_len, dtype=np.float32), 0.0, 0.0

    # Loai DC offset
    sig = samples.astype(np.float32) - float(np.mean(samples))
    raw_rms_mean = float(np.sqrt(np.mean(sig ** 2) + 1e-12))

    # Tinh nang luong truot theo khung 100ms de tim tam giong noi
    win = int(0.1 * SAMPLE_RATE)
    if len(sig) > win:
        sq = sig ** 2
        kernel = np.ones(win, dtype=np.float32) / win
        env = np.sqrt(np.convolve(sq, kernel, mode="same") + 1e-12)
        raw_rms_max = float(np.max(env))
        peak_idx = int(np.argmax(env))
    else:
        raw_rms_max = raw_rms_mean
        peak_idx = len(sig) // 2

    if len(sig) >= target_len:
        start = max(0, min(len(sig) - target_len, peak_idx - target_len // 2))
        seg = sig[start : start + target_len]
    else:
        seg = np.zeros(target_len, dtype=np.float32)
        offset = (target_len - len(sig)) // 2
        seg[offset : offset + len(sig)] = sig

    peak = float(np.max(np.abs(seg)))
    if peak > 1e-4:
        seg = seg / peak
    return seg, raw_rms_mean, raw_rms_max


def extract_features(samples: np.ndarray) -> np.ndarray:
    """Trich 99 dac trung (MFCC, Delta, Energy, ZCR, Spectral Centroid + 3 phan doan thoi gian)."""
    seg, raw_rms_mean, raw_rms_max = align_and_pad(samples)

    # Pre-emphasis
    pre = np.empty_like(seg)
    pre[0] = seg[0]
    pre[1:] = seg[1:] - 0.97 * seg[:-1]

    # Framing vector hoa
    n_frames = 1 + (len(pre) - WIN_LEN) // HOP_LEN
    idx = np.arange(WIN_LEN)[None, :] + np.arange(n_frames)[:, None] * HOP_LEN
    frames = pre[idx] * _HAMMING[None, :]

    # Pho cong suat + Mel filterbank + DCT -> 13 MFCC
    spec = np.fft.rfft(frames, n=N_FFT, axis=1)
    mag = np.abs(spec)
    pow_spec = (mag ** 2) / N_FFT
    mel_e = np.maximum(pow_spec @ _MEL_FB.T, 1e-10)
    log_mel = np.log(mel_e)
    mfcc = dct(log_mel, type=2, axis=1, norm="ortho")[:, :N_MFCC]

    # Delta MFCC
    delta = np.gradient(mfcc, axis=0)

    # Dac trung khung phu: log energy, ZCR, spectral centroid
    log_energy = np.log(np.mean(frames ** 2, axis=1) + 1e-10)[:, None]
    raw_frames = seg[idx]
    zcr = np.mean(np.abs(np.diff(np.signbit(raw_frames), axis=1)), axis=1)[:, None].astype(np.float32)
    mag_sum = np.maximum(np.sum(mag, axis=1, keepdims=True), 1e-8)
    centroid = (np.sum(mag * _FREQS[None, :], axis=1, keepdims=True) / mag_sum) / (SAMPLE_RATE / 2.0)

    frame_feats = np.hstack([mfcc, delta, log_energy, zcr, centroid])  # (n_frames, 29)
    g_mean = np.mean(frame_feats, axis=0)
    g_std = np.std(frame_feats, axis=0)

    # Chia 3 doan thoi gian (dau - giua - cuoi tu) de giu thong tin thu tu am tiet
    thirds = np.array_split(mfcc, 3, axis=0)
    seg_means = np.concatenate([np.mean(t, axis=0) for t in thirds])

    rms_feats = np.array([np.log(raw_rms_mean + 1e-6), np.log(raw_rms_max + 1e-6)], dtype=np.float32)
    return np.concatenate([g_mean, g_std, seg_means, rms_feats]).astype(np.float32)
