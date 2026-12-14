import ast
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "voice_ai"))
from nlp_voice import parse_vietnamese_command as parse  # noqa: E402


def firmware_func(name):
    """Lay nguyen ham thuan tuy tu main.py (MicroPython) de test tren may tinh."""
    src = (ROOT / "main.py").read_text(encoding="utf-8")
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == name)
    ns = {}
    exec(compile(ast.Module([node], []), "main.py", "exec"), ns)
    return ns[name]


def test_wheels_for_straight_turn_and_arc():
    w = firmware_func("huong_banh")
    assert w("f", 0.45) == (1, 1) and w("b", 0.45) == (-1, -1)
    assert w("l", 0.45) == (-1, 1) and w("r", 0.45) == (1, -1)
    assert w("q", 0.45) == (0.45, 1)       # tien + re trai: banh trai (trong) cham lai
    assert w("e", 0.45) == (1, 0.45)       # tien + re phai: banh phai (trong) cham lai
    assert w("s", 0.45) == (0, 0) and w("?", 0.45) == (0, 0)


def test_arc_keeps_both_wheels_forward_and_inner_slower():
    w = firmware_func("huong_banh")
    for ratio in (0.0, 0.3, 0.9):
        l, r = w("q", ratio)
        assert l >= 0 and r > 0 and l <= r
        l, r = w("e", ratio)
        assert l > 0 and r >= 0 and r <= l


def test_firmware_pwm_duty_is_integer():
    src = (ROOT / "main.py").read_text(encoding="utf-8")
    assert "en.duty(min(int(abs(toc)), 1023))" in src     # MicroPython: duty() khong nhan float


@pytest.mark.parametrize("text,val,desc", [
    ("tiến rẽ trái", "q", "Tiến rẽ trái"), ("đi tới phải", "e", "Tiến rẽ phải"),
    ("vừa tiến vừa rẽ phải", "e", "Tiến rẽ phải"), ("cua trái", "q", "Tiến rẽ trái"),
    ("lượn phải", "e", "Tiến rẽ phải"), ("tiến sang trái", "q", "Tiến rẽ trái"),
])
def test_voice_arc_phrases(text, val, desc):
    r = parse(text)
    assert r["val"] == val and r["desc"] == desc and r["duration_ms"] == 1500


@pytest.mark.parametrize("text,val", [
    ("quay trái", "l"), ("rẽ phải", "r"), ("trái", "l"), ("xoay phải", "r"),
    ("tiến", "f"), ("lùi", "b"), ("dừng", "s"), ("tiến trái phải", "l"),
])
def test_voice_non_arc_phrases_unchanged(text, val):
    assert parse(text)["val"] == val


def test_voice_arc_duration():
    assert parse("lượn phải 3 giây")["duration_ms"] == 3000
