"""Tai thu vien + model nhan dien vat the (TensorFlow.js + COCO-SSD) ve static/vendor de chay offline tren dien thoai.

Chi can chay 1 lan (server tu goi khi khoi dong). ~32 MB tai ve, ~19 MB luu lai. Khong commit vao git.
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
)


def _model_files():
    manifest = VENDOR / "coco" / "model.json"
    if not manifest.exists():
        return None
    paths = [p for g in json.loads(manifest.read_text(encoding="utf-8"))["weightsManifest"] for p in g["paths"]]
    return ["model.json"] + paths


def is_ready() -> bool:
    names = _model_files()
    if not names or not all((VENDOR / "coco" / n).exists() for n in names):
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
        coco = VENDOR / "coco"
        coco.mkdir(exist_ok=True)
        if not (coco / "model.json").exists():
            log("[camera] Dang tai model COCO-SSD ...")
            (coco / "model.json").write_bytes(_get(f"{MODEL_BASE}/model.json"))
        for name in _model_files() or []:
            if not (coco / name).exists():
                log(f"[camera]   {name}")
                (coco / name).write_bytes(_get(f"{MODEL_BASE}/{name}", timeout=300))
        log("[camera] Model nhan dien vat the san sang.")
        return is_ready()
    except Exception as e:  # mang chan, het dung luong, ...
        log(f"[camera] Khong tai duoc model nhan dien vat the: {e}")
        return False


if __name__ == "__main__":
    ensure_assets()
