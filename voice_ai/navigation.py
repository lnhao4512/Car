"""Dieu huong cho xe: tim duong ngan nhat tren luoi (A*), doi duong ve tay thanh lenh, va chay lenh.

Xe KHONG co encoder/la ban nen day la dieu khien "vong ho" (open-loop): quang duong = thoi gian x van toc,
goc quay = thoi gian x toc do quay. Can hieu chinh (calibration) cho xe that va sai so se tich luy dan.

Quy uoc luoi: grid[r][c] == 1 la vat can, 0 la o trong. Huong: 0=Bac(len), 1=Dong(phai), 2=Nam, 3=Tay.
Quy uoc goc: do, 0 = len tren ban do, tang theo chieu kim dong ho (re phai = +).
"""
import heapq
import math
import threading
import time

DR = (-1, 0, 1, 0)
DC = (0, 1, 0, -1)

DEFAULT_CAL = {
    "cm_per_s": 25.0,      # van toc di thang o TOC_THANG hien tai (do bang thuoc)
    "ms_per_deg": 6.1,     # thoi gian quay tai cho 1 do (main.py: T_QUAY=0.55s ~ 90 do)
    "settle_ms": 250,      # thoi gian cho xe dung han truoc khi lenh ke tiep
}


# ---------------------------------------------------------------- luoi + A*
def inflate(grid, n=1):
    """Phinh vat can ra n o de xe (co be rong) khong sat vach."""
    if n <= 0:
        return [row[:] for row in grid]
    rows, cols = len(grid), len(grid[0])
    out = [row[:] for row in grid]
    for r in range(rows):
        for c in range(cols):
            if grid[r][c]:
                for dr in range(-n, n + 1):
                    for dc in range(-n, n + 1):
                        rr, cc = r + dr, c + dc
                        if 0 <= rr < rows and 0 <= cc < cols:
                            out[rr][cc] = 1
    return out


def astar(grid, start, goal, start_heading=0, turn_cost=0.6):
    """Duong ngan nhat (4 huong) co phat khi re, de xe it phai quay. Tra ve list o (r, c) hoac None."""
    rows, cols = len(grid), len(grid[0])
    for name, (r, c) in (("start", start), ("goal", goal)):
        if not (0 <= r < rows and 0 <= c < cols):
            raise ValueError(f"{name} nam ngoai ban do")
        if grid[r][c]:
            raise ValueError(f"{name} dang nam tren vat can")

    def h(r, c):
        return abs(r - goal[0]) + abs(c - goal[1])

    start_state = (start[0], start[1], start_heading % 4)
    best = {start_state: 0.0}
    prev = {}
    heap = [(h(*start), 0.0, start_state)]
    while heap:
        _, g, state = heapq.heappop(heap)
        if g > best.get(state, math.inf):
            continue
        r, c, hd = state
        if (r, c) == tuple(goal):
            cells = [(r, c)]
            while state in prev:
                state = prev[state]
                if (state[0], state[1]) != cells[-1]:
                    cells.append((state[0], state[1]))
            return cells[::-1]
        for nh in range(4):
            turn = min((nh - hd) % 4, (hd - nh) % 4)
            nr, nc = r + DR[nh], c + DC[nh]
            if not (0 <= nr < rows and 0 <= nc < cols) or grid[nr][nc]:
                continue
            ng = g + 1.0 + turn_cost * turn
            ns = (nr, nc, nh)
            if ng < best.get(ns, math.inf):
                best[ns] = ng
                prev[ns] = state
                heapq.heappush(heap, (ng + h(nr, nc), ng, ns))
    return None


def cells_to_steps(cells, start_heading=0):
    """Chuoi o -> cac buoc [('turn', do), ('fwd', so_o)] (gop cac o di thang lien tiep)."""
    steps, heading, run = [], start_heading % 4, 0
    for (r0, c0), (r1, c1) in zip(cells, cells[1:]):
        nh = list(zip(DR, DC)).index((r1 - r0, c1 - c0))
        if nh != heading:
            if run:
                steps.append(("fwd", run))
                run = 0
            d = ((nh - heading) % 4) * 90
            steps.append(("turn", d if d <= 180 else d - 360))
            heading = nh
        run += 1
    if run:
        steps.append(("fwd", run))
    return steps


def grid_steps_to_cm(steps, cell_cm):
    return [("turn", v) if k == "turn" else ("fwd", v * cell_cm) for k, v in steps]


# ---------------------------------------------------------------- duong ve tay
def _perp_dist(p, a, b):
    (x, y), (x1, y1), (x2, y2) = p, a, b
    dx, dy = x2 - x1, y2 - y1
    if dx == 0 and dy == 0:
        return math.hypot(x - x1, y - y1)
    t = max(0, min(1, ((x - x1) * dx + (y - y1) * dy) / (dx * dx + dy * dy)))
    return math.hypot(x - (x1 + t * dx), y - (y1 + t * dy))


def simplify(points, eps):
    """Douglas-Peucker: bo bot diem de duong ve tay thanh vai doan thang."""
    if len(points) < 3:
        return list(points)
    idx, dmax = 0, 0.0
    for i in range(1, len(points) - 1):
        d = _perp_dist(points[i], points[0], points[-1])
        if d > dmax:
            idx, dmax = i, d
    if dmax > eps:
        return simplify(points[: idx + 1], eps)[:-1] + simplify(points[idx:], eps)
    return [points[0], points[-1]]


def polyline_to_steps(points_cm, start_heading_deg=0.0, eps_cm=4.0, min_seg_cm=3.0):
    """Cac diem (x, y) tinh bang cm (y huong XUONG nhu canvas) -> ('turn', do), ('fwd', cm)."""
    pts = simplify(points_cm, eps_cm)
    steps, heading = [], float(start_heading_deg)
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        dx, dy = x1 - x0, y1 - y0
        dist = math.hypot(dx, dy)
        if dist < min_seg_cm:
            continue
        target = math.degrees(math.atan2(dx, -dy))  # 0 = len, + = sang phai
        diff = (target - heading + 180) % 360 - 180
        if abs(diff) >= 3:
            steps.append(("turn", round(diff, 1)))
        steps.append(("fwd", round(dist, 1)))
        heading = target
    return steps


# ---------------------------------------------------------------- buoc -> lenh xe
def steps_to_commands(steps, cal=None):
    """Doi buoc thanh lenh gui ESP32: {'val': f|l|r, 'ms', 'desc', 'turn_deg', 'fwd_cm'}."""
    cal = {**DEFAULT_CAL, **(cal or {})}
    cmds = []
    for kind, v in steps:
        if kind == "turn":
            ms = int(round(abs(v) * cal["ms_per_deg"]))
            if ms >= 1:
                cmds.append({"val": "r" if v > 0 else "l", "ms": ms, "turn_deg": v, "fwd_cm": 0.0,
                             "desc": f"Quay {'phải' if v > 0 else 'trái'} {abs(v):.0f}°"})
        else:
            ms = int(round(v / cal["cm_per_s"] * 1000))
            if ms >= 1:
                cmds.append({"val": "f", "ms": ms, "turn_deg": 0.0, "fwd_cm": float(v),
                             "desc": f"Tiến {v:.0f} cm"})
    return cmds


def plan_grid(grid, start, goal, start_heading, cell_cm, cal=None, safety=1, turn_cost=0.6):
    """Day du: luoi -> (cells, steps, commands). Tra ve None neu khong co duong."""
    rows, cols = len(grid), len(grid[0])
    for name, (r, c) in (("start", start), ("goal", goal)):
        if not (0 <= r < rows and 0 <= c < cols):
            raise ValueError(f"{name} nam ngoai ban do")
        if grid[r][c]:
            raise ValueError(f"{name} dang nam tren vat can")
    safe = inflate(grid, safety)
    for r, c in (start, goal):
        safe[r][c] = 0  # diem dau/cuoi luon hop le du sat vat can
    cells = astar(safe, start, goal, start_heading, turn_cost)
    if cells is None:
        return None
    steps = cells_to_steps(cells, start_heading)
    return {"cells": cells, "steps": steps, "commands": steps_to_commands(grid_steps_to_cm(steps, cell_cm), cal)}


def estimate_total_s(commands, cal=None):
    cal = {**DEFAULT_CAL, **(cal or {})}
    return sum(c["ms"] + cal["settle_ms"] for c in commands) / 1000.0


# ---------------------------------------------------------------- bo chay lenh
class PathRunner:
    """Chay tuan tu danh sach lenh tren 1 luong rieng; stop() huy ngay lap tuc va gui lenh dung."""

    def __init__(self, send, cal=None, sleep=time.sleep):
        self._send = send            # send(kind, val, duration_ms) -> (ok, msg)
        self._sleep = sleep
        self.cal = {**DEFAULT_CAL, **(cal or {})}
        self._stop = threading.Event()
        self._thread = None
        self._lock = threading.Lock()
        self.state = self._idle_state()

    @staticmethod
    def _idle_state():
        return {"running": False, "index": 0, "total": 0, "desc": "", "error": None,
                "pose": {"x": 0.0, "y": 0.0, "heading": 0.0}, "done": False}

    def status(self):
        with self._lock:
            return {**self.state, "pose": dict(self.state["pose"])}

    def start(self, commands, start_pose=None):
        if self._thread and self._thread.is_alive():
            raise RuntimeError("Xe dang chay mot lo trinh khac")
        self._stop.clear()
        pose = dict(start_pose or {"x": 0.0, "y": 0.0, "heading": 0.0})
        with self._lock:
            self.state = {**self._idle_state(), "running": True, "total": len(commands), "pose": pose}
        self._thread = threading.Thread(target=self._run, args=(commands,), daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._send("c", "s", 0)

    def join(self, timeout=None):
        if self._thread:
            self._thread.join(timeout)

    def _wait(self, ms):
        end = time.monotonic() + ms / 1000.0
        while not self._stop.is_set():
            left = end - time.monotonic()
            if left <= 0:
                return True
            self._sleep(min(0.05, left))
        return False

    def _run(self, commands):
        err = None
        try:
            for i, cmd in enumerate(commands):
                if self._stop.is_set():
                    break
                with self._lock:
                    self.state.update(index=i, desc=cmd["desc"])
                # main.py bo qua kiem tra vat can phia truoc khi han == 600 ms: tranh dung gia tri nay
                dur = cmd["ms"] + 100
                if dur == 600:
                    dur = 601
                ok, msg = self._send("c", cmd["val"], dur)
                if not ok:
                    err = msg
                    break
                if not self._wait(cmd["ms"]):
                    break
                self._send("c", "s", 0)
                self._advance_pose(cmd)
                if not self._wait(self.cal["settle_ms"]):
                    break
            else:
                with self._lock:
                    self.state["done"] = True
                    self.state["index"] = len(commands)
        finally:
            self._send("c", "s", 0)
            with self._lock:
                self.state["running"] = False
                self.state["error"] = err

    def _advance_pose(self, cmd):
        with self._lock:
            p = self.state["pose"]
            if cmd["turn_deg"]:
                p["heading"] = (p["heading"] + cmd["turn_deg"]) % 360
            if cmd["fwd_cm"]:
                a = math.radians(p["heading"])
                p["x"] += cmd["fwd_cm"] * math.sin(a)
                p["y"] -= cmd["fwd_cm"] * math.cos(a)
