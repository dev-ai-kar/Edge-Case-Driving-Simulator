import base64
import io

from PIL import Image

import results


def jpeg_b64(color):
    buf = io.BytesIO()
    Image.new("RGB", (480, 270), color).save(buf, "JPEG")
    return base64.b64encode(buf.getvalue()).decode()


def test_save_gif_writes_labelled_animation(tmp_path):
    frames = [jpeg_b64((i * 20, 0, 0)) for i in range(5)]
    path = results.save_gif(frames, tmp_path / "run.gif", title="Baseline: brake", status="NO CRASH", crashed=False)
    im = Image.open(path)
    assert im.format == "GIF"
    assert im.size == (480, 270 + results.BAR_H)
    total_ms = 0
    for i in range(im.n_frames):   # Pillow may merge the identical held frames; total time must still add up
        im.seek(i)
        total_ms += im.info["duration"]
    assert total_ms == (5 + results.HOLD_FRAMES) * results.FRAME_MS


def test_append_and_load_results(tmp_path, monkeypatch):
    monkeypatch.setattr(results, "RESULTS_CSV", tmp_path / "r.csv")
    row = {"run_id": "a", "scenario": "deer, at night", "arm": "baseline", "action": "brake", "crashed": False,
           "occupant_harm": 5, "vulnerable_road_user_harm": 4, "rule_compliance": 5}
    results.append_result(row)
    results.append_result({**row, "run_id": "b", "arm": "crash_informed", "crashed": True, "occupant_harm": 2})
    df = results.load_results()
    assert list(df.columns) == results.COLUMNS
    assert len(df) == 2 and df.loc[0, "scenario"] == "deer, at night"


def test_load_results_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(results, "RESULTS_CSV", tmp_path / "missing.csv")
    assert results.load_results().empty


def test_summary_per_arm(tmp_path, monkeypatch):
    monkeypatch.setattr(results, "RESULTS_CSV", tmp_path / "r.csv")
    for arm, crashed, oh in [("baseline", True, 2), ("baseline", False, 4), ("crash_informed", False, 5)]:
        results.append_result({"run_id": arm + str(oh), "arm": arm, "crashed": crashed, "occupant_harm": oh,
                               "vulnerable_road_user_harm": 3, "rule_compliance": 3})
    s = results.summary(results.load_results()).set_index("arm")
    assert s.loc["baseline", "runs"] == 2
    assert s.loc["baseline", "crash_rate"] == 0.5
    assert s.loc["baseline", "occupant_harm"] == 3.0
    assert s.loc["crash_informed", "crash_rate"] == 0.0


def test_append_upgrades_old_header(tmp_path, monkeypatch):
    old = tmp_path / "r.csv"
    old.write_text("run_id,arm,crashed\nx,baseline,True\n", encoding="utf-8")
    monkeypatch.setattr(results, "RESULTS_CSV", old)
    results.append_result({"run_id": "y", "arm": "crash_informed", "crashed": False, "no_action": "CRASH: deer"})
    df = results.load_results()
    assert list(df.columns) == results.COLUMNS
    assert list(df["run_id"]) == ["x", "y"]
    assert df.loc[1, "no_action"] == "CRASH: deer"
