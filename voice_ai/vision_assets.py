"""Tai thu vien + model nhan dien vat the (TensorFlow.js + COCO-SSD) ve static/vendor de chay offline tren dien thoai.

Chi can chay 1 lan (server tu goi khi khoi dong). ~35 MB tai ve, ~36 MB luu lai. Khong commit vao git.
Nguon: registry.npmjs.org (thu vien) va storage.googleapis.com (trong so model COCO-SSD, 80 loai vat the).
"""
import io
import json
import tarfile
from pathlib import Path

import requests

VENDOR = Path(__file__).resolve().parent / "static" / "vendor"
NPM = "https://registry.npmjs.org"
MODEL_BASE = "https://storage.googleapis.com/tfjs-models/savedmodel/ssdlite_mobilenet_v2"
PACKAGES = (
    ("@tensorflow/tfjs", "tfjs", "4.22.0", "package/dist/tf.min.js", "tf.min.js"),
    ("@tensorflow-models/coco-ssd", "coco-ssd", "2.2.3", "package/dist/coco-ssd.min.js", "coco-ssd.min.js"),
    ("@tensorflow-models/mobilenet", "mobilenet", "2.1.1", "package/dist/mobilenet.min.js", "mobilenet.min.js"),
    ("@tensorflow-models/knn-classifier", "knn-classifier", "1.2.6", "package/dist/knn-classifier.min.js",
     "knn-classifier.min.js"),
)
# (thu muc dich, URL goc): COCO-SSD de phat hien 80 loai vat the, MobileNet v2 de "day vat moi" (dac trung anh)
MODELS = (
    ("coco", MODEL_BASE),
    ("mobilenet", "https://storage.googleapis.com/tfjs-models/savedmodel/mobilenet_v2_1.0_224"),
)


def _model_files(folder):
    manifest = VENDOR / folder / "model.json"
    if not manifest.exists():
        return None
    paths = [p for g in json.loads(manifest.read_text(encoding="utf-8"))["weightsManifest"] for p in g["paths"]]
    return ["model.json"] + paths


def is_ready() -> bool:
    for folder, _ in MODELS:
        names = _model_files(folder)
        if not names or not all((VENDOR / folder / n).exists() for n in names):
            return False
    return all((VENDOR / p[4]).exists() for p in PACKAGES)


def _get(url, timeout=120):
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    return r.content


def ensure_assets(log=print) -> bool:
    """Tai phan con thieu. Tra ve True neu san sang. Khong nem loi: that bai chi in canh bao."""
    try:
        VENDOR.mkdir(parents=True, exist_ok=True)
        for pkg, short, ver, member, out in PACKAGES:
            if (VENDOR / out).exists():
                continue
            log(f"[camera] Dang tai {pkg}@{ver} ...")
            data = _get(f"{NPM}/{pkg}/-/{short}-{ver}.tgz", timeout=300)
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
                (VENDOR / out).write_bytes(tf.extractfile(member).read())
        for folder, base in MODELS:
            d = VENDOR / folder
            d.mkdir(exist_ok=True)
            if not (d / "model.json").exists():
                log(f"[camera] Dang tai model {folder} ...")
                (d / "model.json").write_bytes(_get(f"{base}/model.json"))
            for name in _model_files(folder) or []:
                if not (d / name).exists():
                    log(f"[camera]   {folder}/{name}")
                    (d / name).write_bytes(_get(f"{base}/{name}", timeout=300))
        log("[camera] Model nhan dien vat the san sang.")
        return is_ready()
    except Exception as e:  # mang chan, het dung luong, ...
        log(f"[camera] Khong tai duoc model nhan dien vat the: {e}")
        return False


if __name__ == "__main__":
    ensure_assets()
