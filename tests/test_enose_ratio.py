"""eNose raw sensor values to G/G0 and resampling onto whole seconds (dev log M19
part F). Synthetic data only."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_kinds import config_text, table_reader  # noqa: F401 - fixture

from breathlab.preprocess.enose import SignalError, resample_whole_seconds, to_ratio
from breathlab.runner import execute_run


def long_signal(values: dict[str, list[float]], seconds: list[float]) -> pd.DataFrame:
    rows = []
    for sensor, series in values.items():
        for i, (t, v) in enumerate(zip(seconds, series, strict=True)):
            rows.append((t, sensor, v, i == 0))
    return pd.DataFrame(rows, columns=["t_s", "sensor", "value", "zero_point"])


def test_resistance_and_conductance_become_g_over_g0() -> None:
    signal = long_signal({"S1": [100.0, 50.0, 200.0]}, [0, 1, 2])
    resistance = to_ratio(signal, "resistance")
    assert resistance["value"].tolist() == pytest.approx([1.0, 2.0, 0.5])  # G/G0 = R0/R
    conductance = to_ratio(signal, "conductance")
    assert conductance["value"].tolist() == pytest.approx([1.0, 0.5, 2.0])  # G/G0 = G/G0
    window = to_ratio(
        long_signal({"S1": [9.0, 11.0, 20.0, 30.0]}, [0, 1, 2, 3]),
        "conductance",
        baseline="window",
        window=(0, 1),
    )
    assert window["zero_point"].tolist() == [True, True, False, False]
    assert window["value"].tolist() == pytest.approx([0.9, 1.1, 2.0, 3.0])
    with pytest.raises(SignalError, match="not positive"):
        to_ratio(long_signal({"S1": [0.0, 1.0]}, [0, 1]), "conductance")
    with pytest.raises(SignalError, match="needs a window"):
        to_ratio(signal, "conductance", baseline="window")


def test_resampling_interpolates_inside_the_range_only() -> None:
    signal = long_signal({"S1": [1.0, 1.5, 2.5, 3.0]}, [0.0, 0.5, 1.5, 2.5])
    out = resample_whole_seconds(signal)
    measured = out[~out["zero_point"]]
    assert measured["t_s"].tolist() == [1, 2]  # 0.5 .. 2.5 -> 1, 2 (0 is the zero point)
    assert measured["value"].tolist() == pytest.approx([2.0, 2.75])
    assert out.loc[out["zero_point"], "t_s"].tolist() == [0]


def write_raw(path: Path, step: float, seed: int) -> Path:
    rng = np.random.default_rng(seed)
    t = np.arange(0, 7) * step
    frame = pd.DataFrame(
        {"t": t, "S1": 100 + 50 * rng.random(len(t)), "S2": 200 + 50 * rng.random(len(t))}
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


def test_raw_half_second_data_run_through_the_enose_steps(
    tmp_path: Path,
    write_config,
    table_reader,  # noqa: F811
) -> None:
    root = tmp_path / "raw"
    for i in range(3):
        write_raw(root / f"p{i}.ttab", step=0.5, seed=i)
    text = config_text(root, reader_params="{quantity: raw}")
    refused = execute_run(write_config(text, "refused.yaml"))
    assert refused.state == "failed"
    text = text.replace(
        "    - {id: features, step: enose.curve}",
        "    - {id: ratio, step: enose.ratio, params: {signal: resistance, resample: true}}\n"
        "    - {id: features, step: enose.curve}",
    )
    outcome = execute_run(write_config(text))
    log = (outcome.run.logs / "run.log").read_text(encoding="utf-8")
    assert outcome.state == "done", log
    assert "3 converted from raw resistance values, resampled to whole seconds" in log
    # 0.5 s steps up to 3 s, zero point at 0: whole seconds 1, 2, 3 per sensor
    assert "enose curve: 3 measurements x 6 values (2 sensors x 3 seconds)" in log
