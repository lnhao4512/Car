"""Huan luyen nhan dien giong noi cho xe: dac trung model nhung (embedding) hoac MFCC, kiem tra khong ro ri du lieu.

Moi mau goc duoc nhan thanh nhieu bien the (doi toc do, nhieu, to/nho) CHI DE HUAN LUYEN. Khi kiem tra cheo
(StratifiedGroupKFold theo mau goc) ta do 2 diem: tren mau sach va tren mau BI MEO (nhanh/cham/on/nho) --
diem thu hai moi phan anh viec noi o dieu kien khac luc thu. Mo hinh tot nhat chon theo trung binh hai diem.
"""
import json
import time
from pathlib import Path

import joblib
import numpy as np
from scipy.signal import resample_poly
from sklearn.ensemble import RandomForestClassifier  # noqa: F401  (giu de tuong thich import cu)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import embeddings
from features import CLIP_SAMPLES, SAMPLE_RATE, load_wav_16k

COMMANDS = ("tien", "lui", "trai", "phai", "dung", "ne", "noise", "tien_trai", "tien_phai")
MIN_REAL_NOISE = 20          # it hon so nay thi bo sung nhieu nen tong hop vao tap huan luyen


def _speed(s, up, down):
    """Doi toc do + cao do (resample_poly up/down): up<down -> nhanh/cao hon, up>down -> cham/tram hon."""
    return resample_poly(s, up, down).astype(np.float32)


def _noisy(s, snr_db, rng):
    p = float(np.mean(s ** 2)) + 1e-9
    return np.clip(s + rng.normal(0, np.sqrt(p / 10 ** (snr_db / 10)), len(s)).astype(np.float32), -1, 1)


def train_variants(s, rng):
    """Bien the dung de HUAN LUYEN."""
    return [_speed(s, 9, 10), _speed(s, 11, 10), _noisy(s, 15, rng), _noisy(s, 20, rng) * 0.5, s * 0.3]


def stress_variants(s, rng):
    """Bien the MEO dung de KIEM TRA do ben (khong bao gio dua vao huan luyen cua cung mau)."""
    return [_speed(s, 7, 8), _speed(s, 8, 7), _noisy(s, 8, rng), s * 0.15]


def synthetic_noise(n, rng):
    """Nhieu nen tong hop (trang, hong, o dien 50 Hz, im lang) de mo hinh biet TU CHOI am thanh khong phai lenh."""
    out, t = [], np.arange(CLIP_SAMPLES) / SAMPLE_RATE
    for i in range(n):
        lvl = float(rng.uniform(0.002, 0.08))
        kind = i % 4
        if kind == 0:
            x = rng.normal(0, lvl, CLIP_SAMPLES)
        elif kind == 1:
            x = np.cumsum(rng.normal(0, 1, CLIP_SAMPLES)); x = (x - np.mean(x)) / (np.std(x) + 1e-9) * lvl
        elif kind == 2:
            f0 = float(rng.choice([50, 100, 120]))
            x = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in (1, 2, 3)) * lvl + rng.normal(0, lvl * 0.2, CLIP_SAMPLES)
        else:
            x = rng.normal(0, lvl * 0.05, CLIP_SAMPLES)
        out.append(np.clip(x, -1, 1).astype(np.float32))
    return out


def _candidates(feature_kinds):
    c = {"Baseline_DecisionTree": ("mfcc", DecisionTreeClassifier(max_depth=4, random_state=42))}
    c["MFCC_SVM"] = ("mfcc", Pipeline([("s", StandardScaler()),
                                      ("c", SVC(C=3.0, probability=True, class_weight="balanced", random_state=42))]))
    c["MFCC_MLP"] = ("mfcc", Pipeline([("s", StandardScaler()),
                                      ("c", MLPClassifier((64, 32), max_iter=500, random_state=42))]))
    if "emb" in feature_kinds:
        c["EMB_LogReg"] = ("emb", Pipeline([("s", StandardScaler()), ("c", LogisticRegression(C=0.5, max_iter=3000))]))
        c["EMB_MLP"] = ("emb", Pipeline([("s", StandardScaler()),
                                        ("c", MLPClassifier((64, 32), max_iter=500, random_state=42))]))
        c["EMB_SVM"] = ("emb", Pipeline([("s", StandardScaler()),
                                        ("c", SVC(C=3.0, probability=True, class_weight="balanced", random_state=42))]))
    return c


def train_from_dataset(dataset_dir: Path, model_path: Path, report_path: Path = None, log=print):
    t0 = time.time()
    clips, labels_real, counts = [], [], {}
    for label in COMMANDS:
        folder = dataset_dir / label
        files = sorted(folder.glob("*.wav")) if folder.exists() else []
        if files:
            counts[label] = len(files)
        for fp in files:
            clips.append(load_wav_16k(fp)[:CLIP_SAMPLES])
            labels_real.append(label)
    if len(counts) < 2:
        raise ValueError("Can it nhat 2 lop lenh co file .wav trong dataset/ de huan luyen!")
    min_per_class = min(v for k, v in counts.items())
    if min_per_class < 3:
        raise ValueError(f"Moi lop can toi thieu 3 mau thu am (hien co toi thieu {min_per_class} mau).")

    use_emb = embeddings.ensure_models(log) and embeddings.available()
    kinds = ("mfcc", "emb") if use_emb else ("mfcc",)
    log(f"[voice] Trich dac trung ({' + '.join(kinds)}) tu {len(clips)} mau...")
    rng = np.random.default_rng(42)

    def feats(sig):
        return {k: embeddings.extract(sig, k) for k in kinds}

    # hang: (feats, label, nhom, loai) -- loai: orig | aug | stress | synth
    rows = []
    for gid, (sig, lab) in enumerate(zip(clips, labels_real)):
        rows.append((feats(sig), lab, gid, "orig"))
        rows += [(feats(v), lab, gid, "aug") for v in train_variants(sig, rng)]
        rows += [(feats(v), lab, gid, "stress") for v in stress_variants(sig, rng)]
    n_synth = 0
    if counts.get("noise", 0) < MIN_REAL_NOISE:
        n_synth = MIN_REAL_NOISE * 2 - counts.get("noise", 0)
        rows += [(feats(v), "noise", -1, "synth") for v in synthetic_noise(n_synth, rng)]

    y = np.array([r[1] for r in rows])
    groups = np.array([r[2] for r in rows])
    kind_of = np.array([r[3] for r in rows])
    X = {k: np.array([r[0][k] for r in rows]) for k in kinds}
    labels_sorted = sorted(set(y))

    real_idx = np.array([i for i, r in enumerate(rows) if r[3] == "orig"])
    n_splits = min(5, min_per_class)
    cv = StratifiedGroupKFold(n_splits=n_splits)
    cands = _candidates(kinds)
    pred = {n: {"orig": ([], []), "stress": ([], [])} for n in cands}

    for tr_g, va_g in cv.split(real_idx, y[real_idx], groups[real_idx]):
        tr_groups, va_groups = set(groups[real_idx[tr_g]]), set(groups[real_idx[va_g]])
        tr_mask = np.isin(kind_of, ("orig", "aug", "synth")) & (np.isin(groups, list(tr_groups)) | (groups == -1))
        for name, (fk, est) in cands.items():
            est.fit(X[fk][tr_mask], y[tr_mask])
            for part in ("orig", "stress"):
                m = (kind_of == part) & np.isin(groups, list(va_groups))
                if m.any():
                    pred[name][part][0].extend(y[m])
                    pred[name][part][1].extend(est.predict(X[fk][m]))

    results, best_name, best_score = {}, None, -1.0
    for name in cands:
        yt, yp = pred[name]["orig"]
        st, sp = pred[name]["stress"]
        f1_clean = float(f1_score(yt, yp, average="macro", zero_division=0))
        f1_stress = float(f1_score(st, sp, average="macro", zero_division=0))
        results[name] = {
            "accuracy": round(float(accuracy_score(yt, yp)), 4),
            "macro_f1": round(f1_clean, 4),
            "robust_accuracy": round(float(accuracy_score(st, sp)), 4),
            "robust_macro_f1": round(f1_stress, 4),
            "confusion_matrix": confusion_matrix(yt, yp, labels=labels_sorted).tolist(),
            "features": cands[name][0],
        }
        score = (f1_clean + f1_stress) / 2
        if name != "Baseline_DecisionTree" and score > best_score:
            best_name, best_score = name, score

    fk, best = cands[best_name]
    fit_mask = np.isin(kind_of, ("orig", "aug", "synth"))
    best.fit(X[fk][fit_mask], y[fit_mask])
    joblib.dump({"model": best, "model_name": best_name, "labels": labels_sorted, "feature": fk}, model_path)

    report = {
        "best_model": best_name,
        "best_features": fk,
        "labels": labels_sorted,
        "counts": counts,
        "cv_folds": n_splits,
        "synthetic_noise": n_synth,
        "embedding_model": use_emb,
        "seconds": round(time.time() - t0, 1),
        "models": results,
    }
    if report_path:
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    base = Path(__file__).parent
    rep = train_from_dataset(base / "dataset", base / "voice_model.joblib", base / "report.json")
    print(json.dumps({k: v for k, v in rep.items() if k != "models"}, indent=2, ensure_ascii=False))
    for n, m in rep["models"].items():
        print(f"{'*' if n == rep['best_model'] else ' '} {n:22} sach {m['accuracy']:.3f}  meo {m['robust_accuracy']:.3f}")
