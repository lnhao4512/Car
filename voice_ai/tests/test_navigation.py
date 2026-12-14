import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import navigation as nav  # noqa: E402


def grid_from(rows):
    return [[1 if ch == "#" else 0 for ch in row] for row in rows]


def test_astar_straight_line():
    g = grid_from(["....."])
    cells = nav.astar(g, (0, 0), (0, 4), start_heading=1)
    assert cells == [(0, i) for i in range(5)]


def test_astar_goes_around_wall_with_fewest_turns():
    g = grid_from([
        ".....",
        ".###.",
        ".....",
    ])
    cells = nav.astar(g, (0, 0), (2, 4), start_heading=1)
    assert cells[0] == (0, 0) and cells[-1] == (2, 4)
    assert all(not g[r][c] for r, c in cells)
    # 4 o ngang + 2 o doc = 6 buoc
    assert len(cells) == 7
    turns = [s for s in nav.cells_to_steps(cells, 1) if s[0] == "turn"]
    assert len(turns) == 1  # di Dong 4 o roi re phai xuong 2 o


def test_astar_no_path_and_invalid_points():
    g = grid_from([".#.", ".#.", ".#."])
    assert nav.astar(g, (0, 0), (0, 2)) is None
    with pytest.raises(ValueError):
        nav.astar(g, (0, 1), (0, 2))
    with pytest.raises(ValueError):
        nav.astar(g, (0, 0), (5, 5))


def test_steps_merge_straight_runs_and_turn_signs():
    cells = [(2, 0), (1, 0), (0, 0), (0, 1), (0, 2)]
    # xe dang huong Bac: di 2 o len, re phai (+90), di 2 o
    assert nav.cells_to_steps(cells, 0) == [("fwd", 2), ("turn", 90), ("fwd", 2)]
    # xe dang huong Dong, o dau tien di len -> re trai (-90)
    assert nav.cells_to_steps([(1, 0), (0, 0)], 1) == [("turn", -90), ("fwd", 1)]


def test_u_turn_is_180():
    steps = nav.cells_to_steps([(0, 1), (0, 0)], 1)  # dang huong Dong nhung can di sang Tay
    assert steps[0][0] == "turn" and abs(steps[0][1]) == 180


def test_astar_never_reverses_without_turning():
    g = grid_from(["..."])
    cells = nav.astar(g, (0, 1), (0, 0), start_heading=1)  # dang huong Dong, dich o phia Tay
    steps = nav.cells_to_steps(cells, 1)
    assert steps[0] == ("turn", 180) or steps[0] == ("turn", -180)


def test_inflate_adds_margin():
    g = grid_from([".....", "..#..", "....."])
    big = nav.inflate(g, 1)
    assert big[0][1] == 1 and big[2][3] == 1 and big[0][0] == 0


def test_plan_grid_uses_calibration():
    g = grid_from(["....."])
    plan = nav.plan_grid(g, (0, 0), (0, 4), 1, cell_cm=10, cal={"cm_per_s": 20}, safety=0)
    assert [c["val"] for c in plan["commands"]] == ["f"]
    assert plan["commands"][0]["ms"] == 2000  # 40 cm / 20 cm/s


def test_plan_grid_start_next_to_wall_allowed_with_safety():
    g = grid_from(["#....", ".....", ".....", "....."])
    plan = nav.plan_grid(g, (1, 0), (3, 4), 1, cell_cm=10, safety=1)
    assert plan is not None


def test_plan_grid_blocked_returns_none():
    g = grid_from([".#.", ".#."])
    assert nav.plan_grid(g, (0, 0), (0, 2), 1, 10, safety=0) is None


def test_polyline_square_path():
    # canvas: y xuong. Di len 100, sang phai 100, xuong 100
    pts = [(0, 0), (0, -50), (0, -100), (50, -100), (100, -100), (100, -50), (100, 0)]
    steps = nav.polyline_to_steps(pts)
    assert [s[0] for s in steps] == ["fwd", "turn", "fwd", "turn", "fwd"]
    assert steps[1][1] == pytest.approx(90) and steps[3][1] == pytest.approx(90)
    assert steps[0][1] == pytest.approx(100) and steps[4][1] == pytest.approx(100)


def test_polyline_left_turn_and_noise_filtered():
    pts = [(0, 0), (0.5, -30), (-0.5, -60), (0, -100), (-80, -100)]
    steps = nav.polyline_to_steps(pts, eps_cm=4)
    assert [s[0] for s in steps] == ["fwd", "turn", "fwd"]
    assert steps[1][1] == pytest.approx(-90)


def test_polyline_initial_heading_compensated():
    steps = nav.polyline_to_steps([(0, 0), (50, 0)], start_heading_deg=0)
    assert steps == [("turn", 90.0), ("fwd", 50.0)]
    steps = nav.polyline_to_steps([(0, 0), (50, 0)], start_heading_deg=90)
    assert steps == [("fwd", 50.0)]


def test_steps_to_commands_timing():
    cal = {"cm_per_s": 50, "ms_per_deg": 5}
    cmds = nav.steps_to_commands([("turn", -90), ("fwd", 100)], cal)
    assert cmds[0]["val"] == "l" and cmds[0]["ms"] == 450
    assert cmds[1]["val"] == "f" and cmds[1]["ms"] == 2000


class FakeCar:
    def __init__(self, ok=True):
        self.log, self.ok = [], ok

    def send(self, kind, val, dur):
        self.log.append((kind, val, dur))
        return self.ok, "x"


def test_runner_runs_all_and_tracks_pose():
    car = FakeCar()
    r = nav.PathRunner(car.send, cal={"settle_ms": 1})
    cmds = [
        {"val": "f", "ms": 20, "turn_deg": 0.0, "fwd_cm": 10.0, "desc": "a"},
        {"val": "r", "ms": 20, "turn_deg": 90.0, "fwd_cm": 0.0, "desc": "b"},
        {"val": "f", "ms": 20, "turn_deg": 0.0, "fwd_cm": 20.0, "desc": "c"},
    ]
    r.start(cmds)
    r.join(3)
    s = r.status()
    assert s["done"] and not s["running"] and s["error"] is None
    assert s["pose"]["x"] == pytest.approx(20.0) and s["pose"]["y"] == pytest.approx(-10.0)
    vals = [v for k, v, d in car.log if v != "s"]
    assert vals == ["f", "r", "f"]
    assert car.log[-1][1] == "s"


def test_runner_stop_cancels_quickly():
    car = FakeCar()
    r = nav.PathRunner(car.send)
    r.start([{"val": "f", "ms": 5000, "turn_deg": 0.0, "fwd_cm": 100.0, "desc": "long"}])
    time.sleep(0.15)
    t0 = time.monotonic()
    r.stop()
    r.join(2)
    assert time.monotonic() - t0 < 1.0
    s = r.status()
    assert not s["running"] and not s["done"]
    assert car.log[-1] == ("c", "s", 0)


def test_runner_reports_send_failure():
    car = FakeCar(ok=False)
    r = nav.PathRunner(car.send)
    r.start([{"val": "f", "ms": 50, "turn_deg": 0.0, "fwd_cm": 1.0, "desc": "x"}])
    r.join(2)
    s = r.status()
    assert s["error"] == "x" and not s["done"]


def test_runner_avoids_600ms_special_duration():
    car = FakeCar()
    r = nav.PathRunner(car.send, cal={"settle_ms": 1})
    r.start([{"val": "f", "ms": 500, "turn_deg": 0.0, "fwd_cm": 1.0, "desc": "x"}])
    r.join(3)
    durs = [d for k, v, d in car.log if v == "f"]
    assert durs and durs[0] != 600
