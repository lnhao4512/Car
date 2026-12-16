"""Xe tranh vat can + dieu khien qua Wi-Fi / Giong noi: ESP32 + L298N + 3x HC-SR04 (MicroPython).

Doi CHE_DO de test tung phan:  "motor" -> "cambien" -> "us_giua" / "us_trai" / "us_phai" -> "ne" -> "wifi"
CHE_DO = "wifi": xe thu lan luot cac mang trong DS_WIFI, Shell in ra dia chi de mo tren dien thoai.
"""
from machine import Pin, PWM, time_pulse_us
from time import sleep, sleep_ms, sleep_us, ticks_ms, ticks_diff

CHE_DO = "wifi"        # "wifi" | "motor" | "cambien" | "us_giua" | "us_trai" | "us_phai" | "ne"

# ----- Cac mang Wi-Fi xe biet (chi 2.4GHz). Xe uu tien mang dang co song, theo thu tu duoi day -----
DS_WIFI = [
    ("TEN_WIFI_NHA", "MAT_KHAU"),        # Wi-Fi nha
    ("TEN_4G_DIEN_THOAI", "MAT_KHAU"),   # phat 4G tu dien thoai
]

# ----- chinh cho khop xe that -----
# Banh TRAI bi nguoc cuc (-1), banh PHAI dung chieu (1).
DIR_TRAI = -1
DIR_PHAI = 1

DUNG_3_SIEU_AM = True  # True: dung ca 3 con Giua/Trai/Phai; False: chi dung US_GIUA
TOC_THANG = 650        # 0..1023  (L298N can duty cao hon TB6612)
TOC_RE = 850           # Tang luc quay tai cho thang ma sat mat san
KHOANG_CACH_DUNG = 20  # cm (cam bien Giua - du khoang cach phanh/quay dau)
KHOANG_CACH_CANH = 10  # cm (2 cam bien cheo Trai/Phai)
MAT_MANG_MS = 3000     # dang 'chay toi khi bam dung' ma qua thoi gian nay khong nhan duoc yeu cau nao -> tu dung
T_QUAY = 0.55          # giay de quay khoang 90 do
TI_LE_RE = 0.45        # tien + re: banh phia trong quay bang ti le nay x toc do (0 = xoay quanh banh trong)

# ----- chan -----
ena = PWM(Pin(25), freq=1000, duty=0)
in1, in2 = Pin(26, Pin.OUT, value=0), Pin(27, Pin.OUT, value=0)
in3, in4 = Pin(33, Pin.OUT, value=0), Pin(32, Pin.OUT, value=0)
enb = PWM(Pin(14), freq=1000, duty=0)
# 3 cam bien sieu am: (TRIG, ECHO). Moi ECHO phai qua cau phan ap rieng.
US_GIUA = (Pin(16, Pin.OUT, value=0), Pin(39, Pin.IN))   # RX2 / VN
US_TRAI = (Pin(17, Pin.OUT, value=0), Pin(34, Pin.IN))   # TX2 / D34
US_PHAI = (Pin(18, Pin.OUT, value=0), Pin(35, Pin.IN))   # D18 / D35


def _banh(en, a, b, toc):
    a.value(toc > 0)
    b.value(toc < 0)
    en.duty(min(int(abs(toc)), 1023))


def huong_banh(lenh, ti_le):
    """Lenh -> (trai, phai) trong -1..1. q = tien + re trai, e = tien + re phai (banh trong cham lai)."""
    return {"f": (1, 1), "b": (-1, -1), "l": (-1, 1), "r": (1, -1),
            "q": (ti_le, 1), "e": (1, ti_le)}.get(lenh, (0, 0))


def chay(trai, phai):
    """Toc do -1023..1023, duong = tien, am = lui."""
    _banh(ena, in1, in2, trai * DIR_TRAI)
    _banh(enb, in3, in4, phai * DIR_PHAI)


def dung():
    chay(0, 0)


def khoang_cach(cam_bien=US_GIUA):
    """cm; tra ve 999 neu khong nhan duoc tieng vong hoac nhieu < 1 cm."""
    trig, echo = cam_bien
    trig.value(0)
    sleep_us(2)
    trig.value(1)
    sleep_us(10)
    trig.value(0)
    t = time_pulse_us(echo, 1, 10000)  # timeout 10ms (~170cm) de phan ung nhanh
    if t <= 60:
        return 999
    return t / 58


def quet_3_huong():
    """Tra ve (giua, trai, phai) theo cm; dung xe ngay neu phia truoc co vat can."""
    g = khoang_cach(US_GIUA)
    if g < KHOANG_CACH_DUNG:
        dung()
    if not DUNG_3_SIEU_AM:
        return g, 999, 999
    sleep_ms(12)
    t = khoang_cach(US_TRAI)
    sleep_ms(12)
    p = khoang_cach(US_PHAI)
    return g, t, p


class Huy(Exception):
    """Nguoi dung bam dung / doi che do giua luc dang ne vat can."""


ngat = None              # ham tra ve True neu can huy (dung cho che do wifi)


def cho(giay):
    bat_dau = ticks_ms()
    while ticks_diff(ticks_ms(), bat_dau) < giay * 1000:
        if ngat and ngat():
            raise Huy
        sleep_ms(10)


def buoc(trai, phai, giay):
    chay(trai, phai)
    cho(giay)
    dung()
    cho(0.15)


def xu_ly_ne_tu_do(g, t, p):
    """Tranh vat can tu do: dung ngay -> lui -> re sang huong trong hon hoac quay dau 180 do."""
    print("NE! Giua=%.0f Trai=%.0f Phai=%.0f cm" % (g, t, p))
    if g < KHOANG_CACH_DUNG:
        dung()
        buoc(-TOC_THANG, -TOC_THANG, 0.30)
        if t < KHOANG_CACH_CANH and p < KHOANG_CACH_CANH:
            buoc(TOC_RE, -TOC_RE, T_QUAY * 2)    # bi chan ca 2 ben -> quay dau 180 do
        elif p >= t:
            buoc(TOC_RE, -TOC_RE, T_QUAY)        # phai thoang hon -> re phai
        else:
            buoc(-TOC_RE, TOC_RE, T_QUAY)        # trai thoang hon -> re trai
    elif t < KHOANG_CACH_CANH and p < KHOANG_CACH_CANH:
        dung()
        buoc(-TOC_THANG, -TOC_THANG, 0.35)
        buoc(TOC_RE, -TOC_RE, T_QUAY * 2)
    elif t < KHOANG_CACH_CANH:
        dung()
        buoc(-TOC_THANG, -TOC_THANG, 0.15)
        buoc(TOC_RE, -TOC_RE, T_QUAY * 0.8)      # vat can ben trai -> re phai
    elif p < KHOANG_CACH_CANH:
        dung()
        buoc(-TOC_THANG, -TOC_THANG, 0.15)
        buoc(-TOC_RE, TOC_RE, T_QUAY * 0.8)      # vat can ben phai -> re trai


def test_motor():
    for ten, t, p in (("Banh TRAI tien", 1, 0), ("Banh PHAI tien", 0, 1), ("DI THANG", 1, 1),
                      ("DI LUI", -1, -1), ("Quay TRAI", -1, 1), ("Quay PHAI", 1, -1)):
        print(ten)
        buoc(t * TOC_THANG, p * TOC_THANG, 2)
        sleep(1)


def test_cam_bien():
    while True:
        g, t, p = quet_3_huong()
        print("T(P17/P34)=%.0f | G(P16/SVN)=%.0f | P(P18/P35)=%.0f cm" % (t, g, p))
        sleep(0.35)


def test_1_sieu_am(ten, cb):
    while True:
        d = khoang_cach(cb)
        trang_thai = "VAT CAN!" if d < KHOANG_CACH_DUNG else ("Mat tin hieu (999)" if d >= 999 else "OK")
        print("%s: %.1f cm  [%s]" % (ten, d, trang_thai))
        sleep(0.25)


def chay_ne_tu_do():
    lan_do = ticks_ms()
    while True:
        if ticks_diff(ticks_ms(), lan_do) > 35:
            lan_do = ticks_ms()
            g, t, p = quet_3_huong()
            if g < KHOANG_CACH_DUNG or t < KHOANG_CACH_CANH or p < KHOANG_CACH_CANH:
                xu_ly_ne_tu_do(g, t, p)
                continue
        chay(TOC_THANG, TOC_THANG)
        sleep_ms(5)


TRANG = """<!DOCTYPE html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,user-scalable=no"><title>Xe tranh vat can</title>
<style>body{margin:0;background:#111;color:#eee;font-family:sans-serif;text-align:center;user-select:none;-webkit-user-select:none}
button{font-size:20px;border:0;border-radius:14px;background:#2d3b5c;color:#fff;touch-action:none;height:80px}
.g{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;max-width:360px;margin:12px auto;padding:0 10px}
.on{background:#2fbf71}.stop{background:#e5484d}</style></head><body>
<h3 id="tt">Che do: LAI TAY</h3>
<div class="g"><button id="tay" class="on" onclick="mode('tay')">Lai tay</button><button id="ne" onclick="mode('ne')">Tu tranh</button><button class="stop" onclick="mode('tay')">DUNG</button></div>
<p id="us" style="font-size:14px;color:#9cf">Sieu am T / G / P: -- <button style="height:32px;font-size:13px;padding:0 10px" onclick="doUS()">Do thu</button></p>
<div class="g"><button data-c="q">&#8598;</button><button data-c="f">&#9650;</button><button data-c="e">&#8599;</button>
<button data-c="l">&#9664;</button><button class="stop" data-c="s">&#9632;</button><button data-c="r">&#9654;</button>
<span></span><button data-c="b">&#9660;</button><span></span></div>
<p>Toc do: <span id="v">650</span></p>
<input type="range" min="450" max="1023" value="650" style="width:80%" oninput="v.textContent=this.value" onchange="g('/v?x='+this.value)">
<script>
let h=null; const g=u=>fetch(u).catch(()=>{tt.textContent='Mat ket noi'});
function mode(m){g('/m?x='+m);['tay','ne'].forEach(k=>document.getElementById(k).className=(k==m?'on':''));
 tt.textContent='Che do: '+(m=='tay'?'LAI TAY':'TU TRANH VAT CAN')}
function tha(){if(h){clearInterval(h);h=null;g('/c?x=s')}}
async function doUS(){let r=await fetch('/sensors').then(x=>x.text()); us.firstChild.textContent=r+' ';}
document.querySelectorAll('[data-c]').forEach(b=>{
 b.addEventListener('pointerdown',e=>{e.preventDefault();b.setPointerCapture(e.pointerId);
   if(tay.className!='on')mode('tay'); clearInterval(h); const u='/c?x='+b.dataset.c; g(u); h=setInterval(()=>g(u),200)});
 ['pointerup','pointercancel','lostpointercapture'].forEach(n=>b.addEventListener(n,tha))});
document.addEventListener('contextmenu',e=>e.preventDefault());
</script></body></html>"""

CONG = 80


def chay_wifi():
    global ngat, TOC_THANG, TOC_RE, TI_LE_RE
    import network
    import socket
    import select

    ap = network.WLAN(network.AP_IF)
    ap.active(False)
    sta = network.WLAN(network.STA_IF)
    sta.active(False)
    sleep_ms(250)
    sta.active(True)
    sleep_ms(250)
    ip = None
    try:
        thay = [m[0].decode() for m in sta.scan()]
    except OSError:
        thay = []
    print("Mang thay duoc:", thay)
    # mang dang co song thu truoc; neu scan loi thi van thu het
    thu_tu = [m for m in DS_WIFI if m[0] in thay] or list(DS_WIFI)
    for ten, mk in thu_tu:
        print("Dang vao Wi-Fi", ten, "...")
        for lan in range(2):
            try:
                if sta.isconnected():
                    sta.disconnect()
                    sleep_ms(200)
                sta.connect(ten, mk)
                bat_dau = ticks_ms()
                while not sta.isconnected() and ticks_diff(ticks_ms(), bat_dau) < 12000:
                    sleep_ms(200)
                if sta.isconnected():
                    break
            except OSError as e:
                print("Loi Wi-Fi (thu lai):", e)
                sta.active(False)
                sleep_ms(400)
                sta.active(True)
                sleep_ms(300)
        if sta.isconnected():
            ip = sta.ifconfig()[0]
            print("Da vao", ten)
            break
        print("Khong vao duoc", ten, "(sai mat khau, mang 5GHz, hoac o xa).")
    if ip is None:                      # du phong: xe tu phat Wi-Fi
        sta.active(False)
        ap = network.WLAN(network.AP_IF)
        ap.active(True)
        ap.config(essid="XeTranhVatCan", password="12345678", authmode=network.AUTH_WPA_WPA2_PSK)
        ip = "192.168.4.1"
        print('Xe tu phat Wi-Fi "XeTranhVatCan", mat khau 12345678')
    sv = socket.socket()
    sv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sv.bind(("0.0.0.0", CONG))
    sv.listen(4)
    print("=== MO TREN DIEN THOAI:  http://%s ===" % ip)
    st = {"mode": "tay", "cmd": "s", "luc": ticks_ms(), "han": 600, "nghe": ticks_ms()}

    def xu_ly():
        global TOC_THANG, TOC_RE, TI_LE_RE
        if not select.select([sv], [], [], 0)[0]:
            return
        c, _ = sv.accept()
        try:
            c.settimeout(0.15)
            dong = c.recv(2048).split(b" ")
            url = dong[1].decode() if len(dong) > 1 else "/"
            if len(dong) > 1:
                st["nghe"] = ticks_ms()     # con lien lac duoc voi may chu / dien thoai
            than = b"ok"
            if url == "/":
                than = TRANG.encode()
            elif url.startswith("/m?x="):
                m = url[5:].split("&")[0]
                st["mode"] = "ne" if m == "ne" else "tay"
                st["cmd"] = "s"
            elif url.startswith("/c?x="):
                st["mode"] = "tay"
                st["cmd"], st["luc"] = url[5:6], ticks_ms()
                han = 600
                if "&t=" in url:
                    try:
                        han = max(0, int(url.split("&t=")[1].split("&")[0]))
                    except ValueError:
                        han = 600
                st["han"] = han
            elif url.startswith("/v?x="):
                TOC_THANG = max(0, min(1023, int(url[5:].split("&")[0])))
                TOC_RE = min(1023, TOC_THANG + 100)
            elif url.startswith("/a?x="):
                TI_LE_RE = max(0, min(90, int(url[5:].split("&")[0]))) / 100
            elif url == "/ping":
                than = b"pong"
            elif url == "/status":
                g_d, t_d, p_d = quet_3_huong()
                than = ('{"mode":"%s","cmd":"%s","speed":%d,"arc":%d,"g":%.0f,"t":%.0f,"p":%.0f}'
                        % (st["mode"], st["cmd"], TOC_THANG, int(TI_LE_RE * 100), g_d, t_d, p_d)).encode()
            elif url == "/sensors":
                g_d, t_d, p_d = quet_3_huong()
                than = ("T:%.0f | G:%.0f | P:%.0f cm" % (t_d, g_d, p_d)).encode()
            c.settimeout(2)
            print("Dien thoai yeu cau:", url) if url == "/" else None
            c.sendall(b"HTTP/1.0 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: "
                      + str(len(than)).encode() + b"\r\nConnection: close\r\n\r\n")
            c.sendall(than)
        except (OSError, ValueError):
            pass
        finally:
            c.close()

    def can_huy():
        cur_m = st["mode"]
        xu_ly()
        return st["mode"] != cur_m

    ngat = can_huy
    lan_do = ticks_ms()
    try:
        while True:
            xu_ly()
            if st["mode"] == "tay":
                # het thoi gian lenh (&t=...) thi dung; han=0 giu chay toi khi bam dung hoac mat mang
                if st["han"] == 0 and st["cmd"] != "s" and ticks_diff(ticks_ms(), st["nghe"]) > MAT_MANG_MS:
                    st["cmd"] = "s"         # xoa lenh: co mang lai xe cung khong tu chay tiep
                    print("Mat ket noi -> dung xe")
                con_han = st["han"] == 0 or ticks_diff(ticks_ms(), st["luc"]) < st["han"]
                lenh = st["cmd"] if con_han else "s"
                if lenh in ("f", "q", "e") and ticks_diff(ticks_ms(), lan_do) > 80:
                    lan_do = ticks_ms()
                    if khoang_cach(US_GIUA) < KHOANG_CACH_DUNG:
                        lenh = "s"
                        st["cmd"] = "s"
                t, p = huong_banh(lenh, TI_LE_RE)
                chay(t * TOC_THANG, p * TOC_THANG)
            else:
                if ticks_diff(ticks_ms(), lan_do) > 35:
                    lan_do = ticks_ms()
                    g, t, p = quet_3_huong()
                    if g < KHOANG_CACH_DUNG or t < KHOANG_CACH_CANH or p < KHOANG_CACH_CANH:
                        dung()
                        try:
                            xu_ly_ne_tu_do(g, t, p)
                        except Huy:
                            dung()
                        continue
                chay(TOC_THANG, TOC_THANG)
            sleep_ms(5)
    finally:
        dung()
        sv.close()


print("Che do:", CHE_DO, "- bat dau sau 3 giay")
sleep(3)
try:
    {
        "wifi": chay_wifi,
        "motor": test_motor,
        "cambien": test_cam_bien,
        "us_giua": lambda: test_1_sieu_am("GIUA (P16/SVN)", US_GIUA),
        "us_trai": lambda: test_1_sieu_am("TRAI (P17/P34)", US_TRAI),
        "us_phai": lambda: test_1_sieu_am("PHAI (P18/P35)", US_PHAI),
        "ne": chay_ne_tu_do,
    }[CHE_DO]()
finally:
    dung()
