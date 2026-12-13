"""Huan luyen mo hinh AI nhan dien giong noi (MFCC + SVM/MLP/RandomForest) khong ro ri du lieu."""
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from features import CLIP_SAMPLES, SAMPLE_RATE, extract_features, load_wav_16k

COMMANDS = ("tien", "lui", "trai", "phai", "dung", "ne", "noise")


def _augment(sig: np.ndarray, rng: np.random.Generator):
    """Tao bien the nhe (dich thoi gian, tang/giam am luong, nhieu nen) cho tap train."""
    out = []
    for shift_ms in (-70, 70):
        shift = int(SAMPLE_RATE * shift_ms / 1000)
        s = np.roll(sig, shift)
        gain = float(rng.uniform(0.85, 1.15))
        noise = rng.normal(0.0, 0.004, size=len(s)).astype(np.float32)
        out.append(np.clip(s * gain + noise, -1.0, 1.0))
    return out


def load_dataset(dataset_dir: Path):
    X, y, groups, is_orig = [], [], [], []
    counts = {}
    rng = np.random.default_rng(42)
    gid = 0

    for label in COMMANDS:
        folder = dataset_dir / label
        if not folder.exists():
            continue
        files = sorted(folder.glob("*.wav"))
        if not files:
            continue
        counts[label] = len(files)
        for fp in files:
            sig = load_wav_16k(fp)
            if len(sig) > CLIP_SAMPLES:
                sig = sig[:CLIP_SAMPLES]
            X.append(extract_features(sig))
            y.append(label)
            groups.append(gid)
            is_orig.append(True)

            # Chi augment khi danh gia bang StratifiedGroupKFold (nhom goc khong bi tach)
            for aug in _augment(sig, rng):
                X.append(extract_features(aug))
                y.append(label)
                groups.append(gid)
                is_orig.append(False)
            gid += 1

    if not X:
        return None, None, None, None, counts
    return np.array(X), np.array(y), np.array(groups), np.array(is_orig), counts


def train_from_dataset(dataset_dir: Path, model_path: Path, report_path: Path = None):
    X, y, groups, is_orig, counts = load_dataset(dataset_dir)
    if X is None or len(counts) < 2:
        raise ValueError("Can it nhat 2 lop lenh co file .wav trong dataset/ de huan luyen!")
    min_per_class = min(counts.values())
    if min_per_class < 3:
        raise ValueError(f"Moi lop can toi thieu 3 mau thu am (hien co toi thieu {min_per_class} mau).")

    n_splits = min(5, min_per_class)
    cv = StratifiedGroupKFold(n_splits=n_splits)

    candidates = {
        "Baseline_DecisionTree": DecisionTreeClassifier(max_depth=4, random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=150, class_weight="balanced", random_state=42),
        "SVM_RBF": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(C=3.0, kernel="rbf", probability=True, class_weight="balanced", random_state=42)),
        ]),
        "MLP_NeuralNet": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)),
        ]),
    }

    results = {}
    best_name, best_f1 = None, -1.0
    labels_sorted = sorted(counts.keys())

    for name, est in candidates.items():
        y_true_all, y_pred_all = [], []
        for tr_idx, va_idx in cv.split(X, y, groups):
            est.fit(X[tr_idx], y[tr_idx])
            # Chi danh gia tren mau GOC (khong tinh mau augment) de so lieu trung thuc
            orig_va = [i for i in va_idx if is_orig[i]]
            preds = est.predict(X[orig_va])
            y_true_all.extend(y[orig_va])
            y_pred_all.extend(preds)

        acc = float(accuracy_score(y_true_all, y_pred_all))
        macro_f1 = float(f1_score(y_true_all, y_pred_all, average="macro", zero_division=0))
        cm = confusion_matrix(y_true_all, y_pred_all, labels=labels_sorted).tolist()
        results[name] = {
            "accuracy": round(acc, 4),
            "macro_f1": round(macro_f1, 4),
            "confusion_matrix": cm,
        }
        if name != "Baseline_DecisionTree" and macro_f1 > best_f1:
            best_f1 = macro_f1
            best_name = name

    # Huan luyen lai mo hinh tot nhat tren toan bo tap du lieu
    best_model = candidates[best_name]
    best_model.fit(X, y)
    joblib.dump({"model": best_model, "model_name": best_name, "labels": labels_sorted}, model_path)

    report = {
        "best_model": best_name,
        "labels": labels_sorted,
        "counts": counts,
        "cv_folds": n_splits,
        "models": results,
    }
    if report_path:
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    base = Path(__file__).parent
    rep = train_from_dataset(base / "dataset", base / "voice_model.joblib", base / "report.json")
    print(json.dumps(rep, indent=2, ensure_ascii=False))
