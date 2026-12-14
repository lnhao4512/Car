"""Phan tich cau noi tieng Viet tu nhien (Web Speech API) -> lenh cho xe_do_line."""
import re
import unicodedata


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFD", (s or "").lower())
    s = "".join(c for c in s if unicodedata.category(c) != "Mn").replace("đ", "d")
    return re.sub(r"\s+", " ", s).strip()


def parse_vietnamese_command(text: str):
    """
    Tra ve dict: {"kind": "c"|"m", "val": str, "duration_ms": int, "desc": str}
    hoac None neu khong nhan ra lenh.
    """
    t = _norm(text)
    if not t:
        return None

    # Bat thoi gian neu nguoi dung noi so giay, vd "tien 3 giay", "quay trai 2s"
    dur_ms = None
    m_sec = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:giay|s\b)", t)
    if m_sec:
        dur_ms = int(float(m_sec.group(1).replace(",", ".")) * 1000)
        dur_ms = max(200, min(10000, dur_ms))

    # Uu tien lenh DUNG khan cap truoc
    if re.search(r"\b(dung|dung lai|dung xe|dung im|stop|ngung)\b", t):
        return {"kind": "c", "val": "s", "duration_ms": 0, "desc": "Dừng xe"}

    if re.search(r"\b(tranh vat can|tu tranh|ne vat can|tu ne|tu do|tu dong)\b", t):
        return {"kind": "m", "val": "ne", "duration_ms": 0, "desc": "Tự chạy & tránh vật cản"}

    # Tien + re (vua di vua queo): can ca tu "tien" lan huong, hoac tu chi duong cong (cua, luon, chech)
    has_l, has_r = bool(re.search(r"\btrai\b", t)), bool(re.search(r"\bphai\b", t))
    if has_l != has_r and not re.search(r"\b(quay|xoay)\b", t):
        fwd = re.search(r"\b(tien|toi|len|di|chay|lai)\b", t)
        curve = re.search(r"\b(cua|luon|chech|vua)\b", t)
        if fwd or curve:
            return {"kind": "c", "val": "q" if has_l else "e", "duration_ms": dur_ms or 1500,
                    "desc": "Tiến rẽ trái" if has_l else "Tiến rẽ phải"}

    if re.search(r"\b(quay trai|re trai|queo trai|sang trai|ben trai|trai)\b", t):
        return {"kind": "c", "val": "l", "duration_ms": dur_ms or 550, "desc": "Quay trái"}

    if re.search(r"\b(quay phai|re phai|queo phai|sang phai|ben phai|phai)\b", t):
        return {"kind": "c", "val": "r", "duration_ms": dur_ms or 550, "desc": "Quay phải"}

    if re.search(r"\b(lui|lui lai|di lui|chay lui|ve sau)\b", t):
        return {"kind": "c", "val": "b", "duration_ms": dur_ms or 1200, "desc": "Lùi lại"}

    if re.search(r"\b(tien|tien len|di thang|chay thang|chay toi|len|toi)\b", t):
        return {"kind": "c", "val": "f", "duration_ms": dur_ms or 1500, "desc": "Tiến thẳng"}

    return None
