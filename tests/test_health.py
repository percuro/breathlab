"""Data health before analysis (U3): devices, dates, lengths, precision (synthetic)."""

from collections import Counter

import numpy as np
import pandas as pd
import pytest

from breathlab.qc.health import (
    SEPARATION_FLAG,
    WARN_DATE,
    WARN_DEVICE,
    WARN_LENGTH,
    auc_ci,
    data_health,
    length_separation,
    precision,
    separation,
)


def study(device_of, day_of, persons=10, per_person=2):
    """``persons`` cases and as many controls, ``per_person`` measurements each."""
    rows, contrast = [], []
    for y in (1, 0):
        for i in range(persons):
            sid = f"s{y}{i}"
            for r in range(per_person):
                mid = f"{sid}_{r}"
                contrast.append({"measurement_id": mid, "subject_id": sid, "y": y})
                rows.append(
                    {
                        "measurement_id": mid,
                        "device_id": device_of(y, i),
                        "acquired_at": pd.Timestamp("2024-01-01") + pd.Timedelta(days=day_of(y, i)),
                    }
                )
    return pd.DataFrame(rows), pd.DataFrame(contrast)


def test_balanced_design_gives_no_warning() -> None:
    table, contrast = study(lambda y, i: f"D{i % 2}", lambda y, i: 3 * i)
    health = data_health(table, contrast, ("patients", "controls"))
    assert health["persons"] == {"case": 10, "control": 10}
    assert health["measurements"] == {"case": 20, "control": 20}
    assert health["devices"] == [
        {"value": "D0", "case": 5, "control": 5},
        {"value": "D1", "case": 5, "control": 5},
    ]
    assert health["warnings"] == []
    assert health["separation"]["date"] == pytest.approx(0.5)


def test_device_and_date_confounding_are_flagged() -> None:
    table, contrast = study(lambda y, i: "A" if y else "B", lambda y, i: 100 * y + i)
    health = data_health(table, contrast, ("patients", "controls"))
    assert health["separation"] == {"device": 1.0, "date": 1.0}
    templates = [w[0] for w in health["warnings"]]
    assert templates == [WARN_DEVICE, WARN_DATE]
    assert health["warnings"][0][1] == {
        "case": "patients",
        "control": "controls",
        "value": "1.00",
    }
    months = {m["value"]: (m["case"], m["control"]) for m in health["months"]}
    assert months["2024-01"] == (0, 20)  # measurements, not persons


def test_one_person_per_device_says_nothing() -> None:
    table, contrast = study(lambda y, i: f"{y}-{i}", lambda y, i: i, per_person=1)
    health = data_health(table, contrast)
    assert "device" not in health["separation"]  # a device with one person is left out


def test_lengths_and_separation_edge_cases() -> None:
    assert length_separation(Counter({60: 5}), Counter({60: 5})) == 0.5
    assert length_separation(Counter({60: 5}), Counter({120: 5})) == 1.0
    assert separation(np.array([1, 1]), np.array([1.0, 2.0])) is None
    table, contrast = study(lambda y, i: "D", lambda y, i: i)
    health = data_health(table, contrast, lengths=(Counter({120: 20}), Counter({60: 20})))
    assert health["separation"]["length"] == 1.0 > SEPARATION_FLAG
    assert [w[0] for w in health["warnings"]] == [WARN_LENGTH]


def test_precision_follows_hanley_mcneil() -> None:
    lo, hi = auc_ci(0.8, 50, 50)
    # by hand: Q1 = 0.667, Q2 = 0.711 -> var = (0.16 + 49 * 0.0267 + 49 * 0.0711) / 2500
    assert (hi - lo) / 2 / 1.96 == pytest.approx(0.0445, abs=0.0005)
    assert auc_ci(0.9, 5, 5)[1] == 1.0  # clipped
    lines = precision(12, 10)
    assert [line[1]["auc"] for line in lines] == ["0.70", "0.80", "0.90"]
    assert precision(1, 10) == []
