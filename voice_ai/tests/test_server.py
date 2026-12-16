import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

import voice_server as vs  # noqa: E402


@pytest.fixture()
def client(monkeypatch, tmp_path):
    sent = []

    def fake_send(kind, val, duration_ms=600, source="manual"):
        sent.append((kind, val, duration_ms, source))
        return True, "HTTP 200"

    monkeypatch.setattr(vs, "send_to_esp32", fake_send)
    monkeypatch.setattr(vs, "CONFIG_PATH", tmp_path / "cfg.json")
    vs.runner._send = lambda k, v, d: fake_send(k, v, d, source="path")
    vs.state.cal = {**vs.nav.DEFAULT_CAL, "settle_ms": 1, "cm_per_s": 100.0, "ms_per_deg": 1.0}
    c = TestClient(vs.app)
    c.sent = sent
    yield c
    vs.runner.stop()
    vs.runner.join(2)


GRID = [[0] * 6 for _ in range(4)]


def body(**kw):
    b = {"grid": GRID, "start": [3, 0], "goal": [3, 5], "heading": 1, "safety": 0, "cell_cm": 10}
    b.update(kw)
    return b


def test_pages_served(client):
    for url in ("/dashboard", "/map", "/"):
        r = client.get(url)
        assert r.status_code == 200 and "<html" in r.text


def test_map_plan_straight(client):
    r = client.post("/api/map/plan", json=body())
    assert r.status_code == 200
    j = r.json()
    assert [c["val"] for c in j["commands"]] == ["f"]
    assert j["commands"][0]["ms"] == 500            # 50 cm @ 100 cm/s
    assert j["cells"][0] == [3, 0] and j["cells"][-1] == [3, 5]
    assert client.sent == []                          # chi xem truoc, khong chay xe


def test_map_plan_errors(client):
    g = [[0, 1, 0]] * 3
    r = client.post("/api/map/plan", json=body(grid=g, start=[0, 0], goal=[0, 2]))
    assert r.status_code == 422
    r = client.post("/api/map/plan", json=body(goal=[9, 9]))
    assert r.status_code == 400
    r = client.post("/api/map/plan", json=body(grid=[[0, 0], [0]]))
    assert r.status_code == 400
    r = client.post("/api/map/plan", json=body(heading=1, cell_cm=0))
    assert r.status_code == 422


def test_map_plan_narrow_gap_lowers_safety_with_warning(client):
    # tuong doc o cot 2, chi chua khe 1 o o hang 2: vung an toan 1 o se bit kin khe nay
    g = [[0, 0, 1, 0, 0] for _ in range(5)]
    g[2][2] = 0
    r = client.post("/api/map/plan", json=body(grid=g, start=[2, 0], goal=[2, 4], safety=1))
    assert r.status_code == 200
    j = r.json()
    assert [2, 2] in j["cells"] and "vùng an toàn" in j["warning"]
    r = client.post("/api/map/plan", json=body(grid=g, start=[2, 0], goal=[2, 4], safety=0))
    assert r.status_code == 200 and r.json()["warning"] is None


def test_map_run_sends_commands_and_finishes(client):
    r = client.post("/api/map/run", json=body())
    assert r.status_code == 200
    vs.runner.join(5)
    st = client.get("/api/telemetry").json()["nav"]
    assert st["done"] and not st["running"]
    fwd = [s for s in client.sent if s[1] == "f"]
    assert fwd and fwd[0][3] == "path"
    assert client.sent[-1][:2] == ("c", "s")


def test_second_run_while_running_conflicts(client):
    big = [[0] * 40 for _ in range(2)]
    r = client.post("/api/map/run", json=body(grid=big, start=[1, 0], goal=[1, 39], cell_cm=100))
    assert r.status_code == 200
    r2 = client.post("/api/map/run", json=body())
    assert r2.status_code == 409
    client.post("/api/nav/stop")
    vs.runner.join(3)
    assert not client.get("/api/telemetry").json()["nav"]["running"]


def test_path_plan_and_run(client):
    pts = [[0, 0], [0, -50], [0, -100], [60, -100]]
    r = client.post("/api/path/plan", json={"points_cm": pts, "heading_deg": 0})
    assert r.status_code == 200
    assert [c["val"] for c in r.json()["commands"]] == ["f", "r", "f"]
    assert client.post("/api/path/run", json={"points_cm": pts}).status_code == 200
    vs.runner.join(5)
    assert client.get("/api/telemetry").json()["nav"]["done"]
    assert client.post("/api/path/plan", json={"points_cm": [[0, 0]]}).status_code == 400
    assert client.post("/api/path/plan", json={"points_cm": [[0, 0], [1, 0]]}).status_code == 422


def test_calibration_persists_and_changes_timing(client):
    r = client.post("/api/nav/calibration", json={"cm_per_s": 50})
    assert r.json()["cal"]["cm_per_s"] == 50
    assert client.get("/api/nav/config").json()["cal"]["cm_per_s"] == 50
    assert vs._load_config()["cal"]["cm_per_s"] == 50
    j = client.post("/api/map/plan", json=body()).json()
    assert j["commands"][0]["ms"] == 1000
    assert client.post("/api/nav/calibration", json={"cm_per_s": -3}).status_code == 422


def test_calibrate_test_and_telemetry_shape(client):
    assert client.post("/api/nav/calibrate_test", json={"kind": "fwd", "ms": 1000}).json()["ok"]
    assert client.post("/api/nav/calibrate_test", json={"kind": "xx"}).status_code == 400
    assert client.post("/api/nav/calibrate_test", json={"kind": "turn_l", "ms": 540}).json()["ok"]
    assert client.sent[-1][:3] == ("c", "l", 540)
    t = client.get("/api/telemetry").json()
    for k in ("esp32_ip", "car", "history", "events", "voice", "nav", "model"):
        assert k in t


def test_transcribe_audio_with_fake_asr(client, monkeypatch):
    import numpy as np
    from features import save_wav_16k
    wav = Path(__file__).parent / "t.wav"
    save_wav_16k(wav, (0.3 * np.sin(np.arange(16000) * 0.1)).astype("float32"))
    monkeypatch.setattr(vs.asr_whisper, "transcribe", lambda s: "quay trái 2 giây")
    try:
        r = client.post("/api/transcribe_audio", files={"file": ("a.wav", wav.read_bytes(), "audio/wav")})
    finally:
        wav.unlink()
    j = r.json()
    assert j["ok"] and j["parsed"]["val"] == "l" and j["parsed"]["duration_ms"] == 2000
    assert ("c", "l", 2000, "whisper") in client.sent
    assert client.get("/api/telemetry").json()["voice"]["text"] == "quay trái 2 giây"


def test_transcribe_missing_dependency_is_reported(client, monkeypatch):
    import numpy as np
    from features import save_wav_16k
    wav = Path(__file__).parent / "t2.wav"
    save_wav_16k(wav, (0.3 * np.sin(np.arange(16000) * 0.1)).astype("float32"))

    def boom(s):
        raise RuntimeError("Chua cai faster-whisper")
    monkeypatch.setattr(vs.asr_whisper, "transcribe", boom)
    try:
        r = client.post("/api/transcribe_audio", files={"file": ("a.wav", wav.read_bytes(), "audio/wav")})
    finally:
        wav.unlink()
    assert r.json()["ok"] is False and "faster-whisper" in r.json()["error"]


def test_vision_report_shows_in_telemetry(client):
    r = client.post("/api/vision/report", json={"objects": [{"label": "person", "vi": "người", "score": 0.91}]})
    assert r.json()["ok"]
    v = client.get("/api/telemetry").json()["vision"]
    assert v["objects"][0]["vi"] == "người" and v["ts"] > 0
    assert client.post("/api/vision/report", json={"objects": [{}] * 51}).status_code == 422


def test_camera_page_and_static_assets(client):
    assert "camera" in client.get("/camera").text.lower()
    assert client.get("/static/map.html").status_code == 200
    assert client.get("/api/vision/assets").json() == {"ready": vs.vision_assets.is_ready()}


def test_vision_assets_not_ready_when_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(vs.vision_assets, "VENDOR", tmp_path)
    assert vs.vision_assets.is_ready() is False


def test_custom_objects_roundtrip_and_validation(client, monkeypatch, tmp_path):
    monkeypatch.setattr(vs, "CUSTOM_PATH", tmp_path / "custom.json")
    assert client.get("/api/vision/custom").json() == {"samples": {}}
    vec = [0.1234567] * 16
    r = client.post("/api/vision/custom", json={"samples": {"Cốc của tôi": [vec, vec], "": [vec]}})
    assert r.json() == {"ok": True, "counts": {"Cốc của tôi": 2}}
    got = client.get("/api/vision/custom").json()["samples"]
    assert got["Cốc của tôi"][0][0] == 0.1235            # lam tron 4 chu so
    assert client.post("/api/vision/custom", json={"samples": {"a": [[1.0] * 16, [1.0] * 8]}}).status_code == 400
    assert client.post("/api/vision/custom", json={"samples": {"a": [[1.0, 2.0]]}}).status_code == 400


JPEG = b"\xff\xd8\xff\xe0" + b"0" * 64 + b"\xff\xd9"


def test_camera_frame_upload_validation_and_latest(client):
    assert client.get("/api/camera/frame.jpg").status_code in (404, 200)
    assert client.post("/api/camera/frame", content=b"not a jpeg").status_code == 400
    assert client.post("/api/camera/frame", content=b"\xff\xd8\xff" + b"0" * 1_600_000).status_code == 400
    assert client.post("/api/camera/frame", content=JPEG).json()["ok"]
    r = client.get("/api/camera/frame.jpg")
    assert r.status_code == 200 and r.content == JPEG and r.headers["content-type"] == "image/jpeg"
    age = client.get("/api/telemetry").json()["camera_age"]
    assert age is not None and age < 5


def test_camera_frames_arriving_out_of_order_are_dropped(client):
    def post(tag, stream, seq):
        return client.post("/api/camera/frame", content=JPEG + tag, headers={"X-Stream": stream, "X-Seq": str(seq)}).json()
    assert "dropped" not in post(b"a", "s1", 2)
    assert post(b"b", "s1", 1)["dropped"]                      # khung cu den tre
    assert client.get("/api/camera/frame.jpg").content == JPEG + b"a"
    assert "dropped" not in post(b"c", "s2", 1)                # tai lai trang -> phien moi dem lai tu 1
    assert client.get("/api/camera/frame.jpg").content == JPEG + b"c"


def test_frame_uploads_are_not_logged():
    import logging
    rec = lambda path: logging.LogRecord("uvicorn.access", 20, "", 0, '%s - "%s %s HTTP/%s" %d', ("1", "POST", path, "1.1", 200), None)
    assert not vs._SkipFrameLog().filter(rec("/api/camera/frame"))
    assert vs._SkipFrameLog().filter(rec("/api/vision/report"))


def test_arc_and_curvature_commands_build_correct_urls(monkeypatch):
    urls = []

    class R:
        status_code = 200

    monkeypatch.setattr(vs.requests, "get", lambda u, timeout=0: urls.append(u) or R())
    vs.state.esp32_ip = "1.2.3.4"
    assert vs.send_to_esp32("c", "q", 1500)[0] and vs.send_to_esp32("a", "30")[0]
    assert urls == ["http://1.2.3.4/c?x=q&t=1500", "http://1.2.3.4/a?x=30"]
    assert vs.LABEL_MAP["tien_trai"][1] == "q" and vs.LABEL_MAP["tien_phai"][1] == "e"
    assert "tien_trai" in vs.COMMANDS and "tien_phai" in vs.COMMANDS


def test_all_pages_use_shared_design_system(client):
    for url in ("/", "/dashboard", "/map", "/camera"):
        html = client.get(url).text
        assert "/static/style.css" in html and "/static/app.js" in html and 'id="appbar"' in html
    for asset in ("/static/style.css", "/static/app.js"):
        assert client.get(asset).status_code == 200


def test_recording_without_speech_never_moves_the_car(client, monkeypatch, tmp_path):
    """Loi that: cham nut roi chua kip noi -> 0.2 giay tieng nen bi AI doan thanh "tien" va xe chay."""
    import numpy as np
    from features import save_wav_16k
    monkeypatch.setattr(vs.asr_whisper, "transcribe", lambda s: "tiến")
    rng = np.random.default_rng(0)
    for seconds, level in ((0.0, 0.0), (0.15, 0.003), (0.15, 0.2), (1.2, 0.0), (1.2, 0.003), (3.0, 0.005)):
        wav = tmp_path / "t.wav"
        save_wav_16k(wav, rng.normal(0, level, int(16000 * seconds)).astype("float32"))
        for api in ("/api/predict_audio", "/api/transcribe_audio"):
            j = client.post(api, files={"file": ("a.wav", wav.read_bytes(), "audio/wav")}).json()
            assert not j.get("executed") and "Chưa nghe thấy" in (j.get("desc") or j.get("error")), (seconds, level, api)
    assert client.sent == []


def test_every_real_command_clip_still_counts_as_speech():
    from features import has_speech, load_wav_16k
    clips = [f for d in ("tien", "lui", "trai", "phai", "dung", "ne") for f in (vs.DATASET_DIR / d).glob("*.wav")]
    assert clips and [f.name for f in clips if not has_speech(load_wav_16k(f))] == []
