import sys
from pathlib import Path

import joblib
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import embeddings  # noqa: E402
import train_voice as tv  # noqa: E402
from features import CLIP_SAMPLES, SAMPLE_RATE, save_wav_16k  # noqa: E402


def make_clip(freq, rng):
    t = np.arange(int(SAMPLE_RATE * 0.5)) / SAMPLE_RATE
    tone = 0.5 * np.sin(2 * np.pi * freq * t) * np.hanning(len(t))
    out = np.zeros(CLIP_SAMPLES, dtype=np.float32)
    start = int(rng.integers(1000, CLIP_SAMPLES - len(t) - 1000))
    out[start:start + len(t)] = tone
    return out + rng.normal(0, 0.003, CLIP_SAMPLES).astype(np.float32)


@pytest.fixture()
def dataset(tmp_path):
    rng = np.random.default_rng(0)
    for lab, f in (("tien", 300), ("lui", 900), ("trai", 1800)):
        d = tmp_path / "ds" / lab
        d.mkdir(parents=True)
        for i in range(6):
            save_wav_16k(d / f"{lab}_{i}.wav", make_clip(f * (1 + 0.03 * i), rng))
    return tmp_path / "ds"


def test_train_falls_back_to_mfcc_without_embedding_model(dataset, tmp_path, monkeypatch):
    monkeypatch.setattr(embeddings, "ensure_models", lambda log=print: False)
    monkeypatch.setattr(embeddings, "available", lambda: False)
    rep = tv.train_from_dataset(dataset, tmp_path / "m.joblib", tmp_path / "r.json", log=lambda m: None)
    assert rep["embedding_model"] is False and rep["best_features"] == "mfcc"
    assert not any(k.startswith("EMB_") for k in rep["models"])
    assert rep["synthetic_noise"] > 0 and "noise" in rep["labels"]
    b = joblib.load(tmp_path / "m.joblib")
    assert b["feature"] == "mfcc"
    clip = make_clip(900, np.random.default_rng(5))
    assert b["model"].predict(embeddings.extract(clip, "mfcc").reshape(1, -1))[0] == "lui"


def test_train_requires_enough_samples(tmp_path):
    (tmp_path / "tien").mkdir()
    save_wav_16k(tmp_path / "tien" / "a.wav", np.zeros(16000, dtype=np.float32))
    with pytest.raises(ValueError):
        tv.train_from_dataset(tmp_path, tmp_path / "m.joblib")


needs_emb = pytest.mark.skipif(not embeddings.available(), reason="chua co model nhung (can Internet 1 lan)")


@needs_emb
def test_embedding_shapes_and_gain_invariance():
    rng = np.random.default_rng(1)
    clip = make_clip(900, rng)
    e = embeddings.embed_clip(clip)
    assert e.shape[1] == 96 and e.shape[0] >= 4
    f = embeddings.pooled_features(clip)
    assert f.shape == (192,)
    quiet = embeddings.pooled_features(clip * 0.1)
    assert np.linalg.norm(f - quiet) / np.linalg.norm(f) < 0.05      # to/nho khong doi dac trung


@needs_emb
def test_train_with_embeddings_selects_and_stores_feature(dataset, tmp_path):
    rep = tv.train_from_dataset(dataset, tmp_path / "m.joblib", tmp_path / "r.json", log=lambda m: None)
    assert rep["embedding_model"] is True
    assert {"EMB_LogReg", "EMB_MLP", "EMB_SVM", "MFCC_MLP"} <= set(rep["models"])
    assert all("robust_accuracy" in m for m in rep["models"].values())
    b = joblib.load(tmp_path / "m.joblib")
    assert b["feature"] == rep["best_features"]
    clip = make_clip(1800, np.random.default_rng(9))
    assert b["model"].predict(embeddings.extract(clip, b["feature"]).reshape(1, -1))[0] == "trai"
