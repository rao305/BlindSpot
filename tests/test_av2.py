from pathlib import Path

import pytest

from tracks.av2 import iter_tracks, read_scenario, tracks_from_rows
from tracks.ind import eligible_by_location
from tracks.windows import cut_windows

pq = pytest.importorskip("pyarrow.parquet")
pa = pytest.importorskip("pyarrow")


def _rows(scenario: str = "s1", city: str = "pittsburgh") -> dict[str, list[object]]:
    rows: dict[str, list[object]] = {
        k: []
        for k in ("scenario_id", "city", "track_id", "object_type", "timestep")
        + ("position_x", "position_y", "heading", "observed")
    }

    def add(tid: str, kind: str, steps: range | list[int]) -> None:
        for s in steps:
            rows["scenario_id"].append(scenario)
            rows["city"].append(city)
            rows["track_id"].append(tid)
            rows["object_type"].append(kind)
            rows["timestep"].append(s)
            rows["position_x"].append(1.0 + 0.5 * s)
            rows["position_y"].append(-2.0)
            rows["heading"].append(0.0)
            rows["observed"].append(s < 50)

    add("bike", "cyclist", range(110))
    add("car", "vehicle", range(110))
    add("gappy", "cyclist", [*range(0, 30), *range(40, 70)])
    add("moto", "motorcyclist", range(110))
    return rows


def _write(root: Path, rows: dict[str, list[object]]) -> Path:
    sid = str(rows["scenario_id"][0])
    folder = root / sid
    folder.mkdir(parents=True)
    path = folder / f"scenario_{sid}.parquet"
    pq.write_table(pa.table(rows), path)
    return path


def test_keeps_only_cyclists_at_10hz() -> None:
    tracks = tracks_from_rows(_rows())
    assert [t.track_id for t in tracks] == ["s1-bike", "s1-gappy"]
    bike = tracks[0]
    assert bike.location_group == "av2_pittsburgh"
    assert len(bike.xy) == 110
    assert bike.timestamps[:3] == (0.0, 0.1, 0.2)
    assert bike.xy[2] == (2.0, -2.0)


def test_missing_timesteps_stay_a_gap() -> None:
    gappy = tracks_from_rows(_rows())[1]
    assert len(gappy.xy) == 60
    for w in cut_windows(gappy, history_s=1.0, future_s=1.0):
        assert not (gappy.timestamps[w.start] < 3.5 < gappy.timestamps[w.end])


def test_conflicting_duplicate_row_is_rejected() -> None:
    rows = _rows()
    for k in rows:
        rows[k].append(rows[k][0])
    rows["position_x"][-1] = 99.0
    with pytest.raises(ValueError, match="two positions"):
        tracks_from_rows(rows)


def test_reads_parquet_and_counts_by_city(tmp_path: Path) -> None:
    _write(tmp_path, _rows("s1", "pittsburgh"))
    _write(tmp_path, _rows("s2", "miami"))
    assert [t.track_id for t in read_scenario(tmp_path / "s1" / "scenario_s1.parquet")] == [
        "s1-bike",
        "s1-gappy",
    ]
    counts = eligible_by_location(iter_tracks(tmp_path))
    # The gappy track's longest stretch is 3 s, one frame short of a 1 s + 2 s window.
    assert counts == {"av2_miami": 1, "av2_pittsburgh": 1}
    assert len(list(iter_tracks(tmp_path, limit=1))) == 2


def test_missing_column_is_named(tmp_path: Path) -> None:
    rows = _rows()
    del rows["city"]
    path = _write(tmp_path, rows)
    with pytest.raises(ValueError, match="city"):
        read_scenario(path)
