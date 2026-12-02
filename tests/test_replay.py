import dataclasses

from broker.config import Settings
from broker.replay import load_trace, parse_ts, percentile, replay

HEADER = "submitted_at,team,gpus,estimated_minutes,actual_minutes,priority,outcome\n"


def write(tmp_path, lines):
    p = tmp_path / "trace.csv"
    p.write_text(HEADER + "\n".join(lines) + "\n")
    return str(p)


def test_timestamps_are_normalised_to_utc():
    assert parse_ts("2025-03-03T10:00:00Z") == parse_ts("2025-03-03T11:00:00+01:00")
    assert parse_ts("2025-03-03T10:00:00Z") == parse_ts("2025-03-03T03:00:00-07:00")
    assert parse_ts("2025-03-03T10:00:00") == parse_ts("2025-03-03T10:00:00Z")      # naive means UTC


def test_bad_gpu_counts_are_reported_not_queued_and_duplicates_are_kept(tmp_path):
    path = write(tmp_path, [
        "2025-03-03T10:00:00Z,vision,1,15,8,normal,succeeded",
        "2025-03-03T10:00:00Z,vision,1,15,8,normal,succeeded",      # exact duplicate: kept
        "2025-03-03T10:05:00Z,nlp,3,60,55,normal,succeeded",
        "2025-03-03T10:06:00Z,nlp,16,120,100,normal,succeeded",
    ])
    rows, invalid = load_trace(path)
    assert len(rows) == 2 and [i["line"] for i in invalid] == [4, 5]
    assert "gpus=3" in invalid[0]["reason"] and "gpus=16" in invalid[1]["reason"]


def test_rows_are_replayed_in_time_order_whatever_the_file_order(tmp_path):
    path = write(tmp_path, [
        "2025-03-03T12:00:00Z,vision,1,15,8,normal,succeeded",
        "2025-03-03T11:00:00+01:00,speech,1,15,8,normal,succeeded",   # 10:00 UTC
    ])
    rows, _ = load_trace(path)
    assert [r["team"] for r in rows] == ["speech", "vision"]


def test_replay_runs_failed_and_cancelled_rows_and_ends_quiet(tmp_path):
    path = write(tmp_path, [
        "2025-03-03T10:00:00Z,vision,2,60,20,normal,succeeded",
        "2025-03-03T10:01:00Z,vision,2,60,5,normal,failed",
        "2025-03-03T10:02:00Z,speech,4,60,7,high,cancelled",
    ])
    rows, _ = load_trace(path)
    r = replay(rows, Settings(p_burst=0, p_never_ready=0))
    assert r["jobs"] == {"total": 3, "never_started": 0}
    assert r["cost"]["total"]["gpu_hours"] > 0                       # failed/cancelled rows count
    assert r["nodes"]["launched"] >= 2
    assert r["wait_minutes"]["ALL"]["p50"] >= 4                      # nobody starts before a node boots


def test_replay_is_deterministic(tmp_path):
    path = write(tmp_path, [f"2025-03-03T10:{m:02d}:00Z,vision,{[1, 2, 4][m % 3]},30,{10 + m},normal,succeeded"
                            for m in range(40)])
    rows, _ = load_trace(path)
    s = Settings()
    assert replay(rows, s) == replay(rows, dataclasses.replace(s))


def test_percentile():
    assert percentile([1, 2, 3, 4, 5], 50) == 3
    assert percentile([10], 99) == 10
    assert percentile([0, 10], 90) == 9
    assert percentile([], 50) is None
