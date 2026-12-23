"""Paired room-air samples: which features come from breath (dev log M19 part E).
Synthetic data only."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_qc import ctx

from breathlab.features import ROLE_COLUMN, FeatureSet
from breathlab.preprocess.steps import PreprocessError
from breathlab.qc.room_air import RoomAir, RoomAirParams, on_breath_metrics, pair_rows


def paired_block(n: int = 20, seed: int = 0) -> FeatureSet:
    """n persons with replicates A/B and one room-air sample each. 'breath' is high in
    breath, 'ambient' equal in breath and room air, 'weak' slightly higher in breath."""
    rng = np.random.default_rng(seed)
    rows, values = [], []
    for i in range(n):
        air = {"breath": rng.normal(5, 1), "ambient": rng.normal(50, 5), "weak": rng.normal(10, 1)}
        for rep in "AB":
            rows.append((f"s{i}", "T0", rep, "study"))
            values.append([rng.normal(40, 4), air["ambient"] + rng.normal(0, 5), air["weak"] + 0.3])
        rows.append((f"s{i}", "T0", None, "room_air"))
        values.append([air["breath"], air["ambient"], air["weak"]])
    index = pd.Index([f"r{i}" for i in range(len(rows))], name="row_id")
    frame = pd.DataFrame(rows, columns=["subject_id", "timepoint", "replicate", ROLE_COLUMN])
    frame.index = index
    frame.insert(0, "measurement_ids", [(f"m{i}",) for i in range(len(rows))])
    X = pd.DataFrame(values, index=index, columns=["breath", "ambient", "weak"])
    return FeatureSet(X, frame, pd.DataFrame(index=X.columns))


def test_pairs_average_replicates_and_count_what_is_unpaired() -> None:
    fs = paired_block(n=5)
    air_rows = fs.rows.index[fs.rows[ROLE_COLUMN] == "room_air"]
    fs.rows.loc[air_rows[0], "subject_id"] = "s1"  # s0 loses its room air, s1 has two
    breath, air, air_all, info = pair_rows(fs, ["subject_id", "timepoint"])
    assert info["pairs"] == 3 and info["study_occasions"] == 5
    assert info["study_occasions_without_room_air"] == 1
    assert info["study_occasions_with_several_room_air"] == 1
    assert len(breath) == len(air) == 3 and len(air_all) == 5
    first = fs.X.loc[
        fs.rows.index[(fs.rows["subject_id"] == "s2") & (fs.rows[ROLE_COLUMN] == "study")]
    ]
    assert np.allclose(breath.loc["s2\x1fT0"], first.mean())


def test_metrics_follow_their_definitions() -> None:
    breath = pd.DataFrame({"x": [10.0, 11.0, 12.0, 1.0]})
    air = pd.DataFrame({"x": [1.0, 2.0, 1.5, 2.0]})
    m = on_breath_metrics(breath, air, air, k_sd=1.0)
    sd = air["x"].std(ddof=1)
    expected = np.mean(breath["x"].to_numpy() > air["x"].to_numpy() + sd)
    assert m.loc["x", "exceeds_share"] == pytest.approx(expected)
    assert m.loc["x", "auc"] == pytest.approx(12.5 / 16)  # 3 beat all air; 1.0 ties one
    assert 0 < m.loc["x", "p_paired"] < 0.5


def test_room_air_filter_keeps_breath_features(tmp_path: Path) -> None:
    fs = paired_block()
    out = RoomAir(RoomAirParams()).run({"features": fs}, ctx(tmp_path))
    assert list(out["features"].X.columns) == ["breath", "weak"] or list(
        out["features"].X.columns
    ) == ["breath"]
    assert "ambient" not in out["features"].X.columns
    assert out["features"].fitted["node"]["columns"] == list(out["features"].X.columns)
    table = out["table"].frame.set_index("quantity")["value"]
    assert table["pairs"] == 20 and table["room air rows"] == 20
    only_auc = RoomAir(RoomAirParams(rule="auc")).run({"features": fs}, ctx(tmp_path))
    assert "breath" in only_auc["features"].X.columns
    flagged = RoomAir(RoomAirParams(action="flag")).run({"features": fs}, ctx(tmp_path))
    assert list(flagged["features"].X.columns) == ["breath", "ambient", "weak"]
    assert flagged["features"].info.loc["ambient", "on_breath"] == False  # noqa: E712
    assert (tmp_path / "share" / "room_air.csv").is_file()
    frozen = RoomAir(RoomAirParams(frozen={"columns": ["breath"]}))
    assert list(frozen.run({"features": fs}, ctx(tmp_path))["features"].X.columns) == ["breath"]


def test_missing_values_do_not_count_against_a_feature() -> None:
    rng = np.random.default_rng(1)
    air = pd.DataFrame({"full": rng.normal(0, 1, 20)}).assign(gaps=lambda d: d["full"])
    breath = pd.DataFrame({"full": rng.normal(30, 1, 20)}).assign(gaps=lambda d: d["full"])
    breath.loc[:2, "gaps"] = np.nan  # 3 values missing in breath ...
    air.loc[17:, "gaps"] = np.nan  # ... and 3 others in room air: 14 complete pairs
    m = on_breath_metrics(breath, air, air, k_sd=3.0)
    assert m["pairs"].tolist() == [20, 14]
    # complete separation stays complete separation
    assert m["auc"].tolist() == [1.0, 1.0] and m["exceeds_share"].tolist() == [1.0, 1.0]
    alone = on_breath_metrics(breath.iloc[3:17], air.iloc[3:17], air, k_sd=3.0)
    columns = ["exceeds_share", "p_paired", "auc"]
    assert m.loc["gaps", columns].tolist() == pytest.approx(alone.loc["gaps", columns].tolist())


def test_features_without_enough_pairs_are_not_assessable(tmp_path: Path) -> None:
    fs = paired_block()
    fs.X["breath_only"] = fs.X["breath"]  # as breath, but found in the room air of 4 only
    air_rows = fs.rows.index[fs.rows[ROLE_COLUMN] == "room_air"]
    fs.X.loc[air_rows[4:], "breath_only"] = np.nan
    fs.X["rare"] = fs.X["breath_only"].where(fs.rows["subject_id"].isin(["s0", "s1"]))
    fs = FeatureSet(fs.X, fs.rows, pd.DataFrame(index=fs.X.columns))
    out = RoomAir(RoomAirParams(rule="auc")).run({"features": fs}, ctx(tmp_path))
    assert list(out["features"].X.columns) == ["breath"]
    table = out["table"].frame.set_index("quantity")["value"]
    assert table["not assessable (fewer than 10 complete pairs)"] == 2
    assert table["of these with enough values in breath, too few in room air"] == 1
    assert "2 feature(s) have fewer than 10 complete pairs" in out["table"].notes
    assert "enter a number for 'not detected'" in out["table"].notes
    each = pd.read_csv(tmp_path / "share" / "room_air.csv").set_index("feature")
    assert each["pairs"].to_dict() == {
        "breath": 20,
        "ambient": 20,
        "weak": 20,
        "breath_only": 4,
        "rare": 2,
    }
    assert not each.loc["breath_only", "assessable"] and not each.loc["breath_only", "on_breath"]
    assert (
        each.loc[["breath_only", "rare"], ["exceeds_share", "p_paired", "auc"]]
        .isna()
        .all(axis=None)
    )
    only = fs.with_X(fs.X[["breath_only"]], "one")
    with pytest.raises(PreprocessError, match="enter a number for 'not detected'"):
        RoomAir(RoomAirParams()).run({"features": only}, ctx(tmp_path))


def test_too_few_pairs_stop(tmp_path: Path) -> None:
    with pytest.raises(PreprocessError, match="5 breath / room-air pair"):
        RoomAir(RoomAirParams()).run({"features": paired_block(n=5)}, ctx(tmp_path))
