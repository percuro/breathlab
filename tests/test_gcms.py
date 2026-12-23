"""GC-MS raw data (dev log M20): readers of the signal kind ``chromatogram``, the per-run
signal steps and the feature steps. Synthetic runs only (``tests/synth/gcms.py``)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from synth.gcms import Compound, simulate, write_andi, write_mzml

from breathlab.io.detect import detect
from breathlab.io.readers import CHROMATOGRAM, ReaderError, get_reader

PEAK = Compound(240.0, 2.0, {43: 1.0, 58: 0.5}, 1.0e5)


@pytest.fixture
def run():
    return simulate([PEAK], rt_range=(60.0, 360.0))


# --- part A: readers ---------------------------------------------------------------------
def test_andi_ms_is_detected_by_content_and_read(tmp_path: Path, run) -> None:
    path = write_andi(tmp_path / "run.cdf", run)
    found = detect(path)
    assert (found.container, found.reader, found.confidence) == ("netcdf3", "andi_ms", 1.0)
    reader = get_reader("andi_ms")()
    assert reader.kind == CHROMATOGRAM
    result = reader.read(path)
    signal = result.signal
    assert list(signal.columns) == ["scan", "rt_s", "mz", "intensity"]
    assert signal["scan"].nunique() == len(run.rt)
    assert np.allclose(signal.groupby("scan")["rt_s"].first(), run.rt)
    assert result.header["n_scans"] == len(run.rt)
    assert result.header["acquired_at"].isoformat() == "2024-03-12T09:15:00"
    assert result.warnings == []
    # the total intensity of every scan is kept
    assert np.allclose(signal.groupby("scan")["intensity"].sum(), run.intensity.sum(axis=1))


def test_andi_ms_variants(tmp_path: Path, run) -> None:
    """Times in minutes, a scale factor and no point_count give the same table."""
    reader = get_reader("andi_ms")()
    plain = reader.read(write_andi(tmp_path / "a.cdf", run)).signal
    other = reader.read(
        write_andi(tmp_path / "b.cdf", run, minutes=True, scale=0.5, point_count=False)
    ).signal
    assert np.allclose(plain.to_numpy(), other.to_numpy())


@pytest.mark.parametrize("where", ["every scan", "last scan"])
def test_andi_ms_point_counts_of_another_file(tmp_path: Path, run, where: str) -> None:
    """Counts that would make scans overlap or pass the end of the data: the points up to the
    next scan are read, with a warning that names no file."""
    from scipy.io import netcdf_file

    reader = get_reader("andi_ms")()
    plain = reader.read(write_andi(tmp_path / "a.cdf", run)).signal
    path = write_andi(tmp_path / "stale.cdf", run)
    with netcdf_file(str(path), "a", mmap=False) as f:
        counts = f.variables["point_count"]
        if where == "every scan":
            counts[:] = counts[:] + 9
        else:
            counts[-1] = counts[-1] + 9
    result = reader.read(path)
    assert np.array_equal(result.signal.to_numpy(), plain.to_numpy())
    assert [w for w in result.warnings if "number of points per scan" in w] == result.warnings
    assert len(result.warnings) == 1 and "stale" not in result.warnings[0]


def test_andi_ms_keeps_gaps_and_refuses_starts_outside_the_data(tmp_path: Path, run) -> None:
    from scipy.io import netcdf_file

    reader = get_reader("andi_ms")()
    path = write_andi(tmp_path / "gaps.cdf", run)
    with netcdf_file(str(path), "a", mmap=False) as f:  # fewer points than there is room for
        counts = f.variables["point_count"]
        counts[:] = counts[:] - 1
        expected = int(counts[:].sum())
    result = reader.read(path)
    assert len(result.signal) == expected and result.warnings == []
    with netcdf_file(str(path), "a", mmap=False) as f:
        f.variables["scan_index"][-1] = 10**8
    with pytest.raises(ReaderError, match="outside the data"):
        reader.read(path)


def test_andi_ms_refuses_other_netcdf(tmp_path: Path) -> None:
    from scipy.io import netcdf_file

    path = tmp_path / "chrom.cdf"
    with netcdf_file(str(path), "w") as f:  # ANDI-Chrom: one detector trace
        f.createDimension("point_number", 3)
        f.createVariable("ordinate_values", "d", ("point_number",))[:] = [1.0, 2.0, 3.0]
    assert detect(path).reader is None
    with pytest.raises(ReaderError, match="not an ANDI-MS file"):
        get_reader("andi_ms")().read(path)
    (tmp_path / "broken.cdf").write_bytes(b"CDF\x01 not really")
    with pytest.raises(ReaderError):
        get_reader("andi_ms")().read(tmp_path / "broken.cdf")


def test_gcms_mzml_reads_the_same_run_as_andi(tmp_path: Path, run) -> None:
    andi = get_reader("andi_ms")().read(write_andi(tmp_path / "r.cdf", run)).signal
    mzml_path = write_mzml(tmp_path / "r.mzML", run)
    # detection keeps the MS reader: the file does not say it holds a GC run
    assert detect(mzml_path).reader == "mzml"
    mzml = get_reader("gcms_mzml")().read(mzml_path).signal
    assert len(mzml) == len(andi)
    assert np.allclose(mzml["rt_s"], andi["rt_s"], atol=1e-3)  # minutes with 5 decimals
    assert np.allclose(mzml[["mz", "intensity"]], andi[["mz", "intensity"]])


def test_empty_scan_keeps_its_place(tmp_path: Path) -> None:
    run = simulate([], rt_range=(0.0, 5.0), scan_interval=1.0, baseline=0.0, drift=0.0)
    run.intensity[:] = 0.0
    run.intensity[1, 3] = 10.0
    signal = get_reader("andi_ms")().read(write_andi(tmp_path / "e.cdf", run)).signal
    assert signal["scan"].tolist() == [0, 1, 2, 3, 4]
    assert signal["mz"].notna().tolist() == [False, True, False, False, False]
    assert signal["intensity"].tolist() == [0.0, 10.0, 0.0, 0.0, 0.0]


def test_min_intensity_parameter(tmp_path: Path, run) -> None:
    path = write_andi(tmp_path / "r.cdf", run)
    full = get_reader("andi_ms")().read(path).signal
    cut = get_reader("andi_ms")(min_intensity=1000.0).read(path).signal
    assert (cut.loc[cut["mz"].notna(), "intensity"] >= 1000.0).all()
    assert len(cut) < len(full)


# --- parts B-D: computations on one run --------------------------------------------------
def _table(tmp_path: Path, run, name: str = "r.cdf"):
    return get_reader("andi_ms")().read(write_andi(tmp_path / name, run)).signal


def test_crop_and_nominal_bins(tmp_path: Path, run) -> None:
    from breathlab.preprocess import gcms

    table = _table(tmp_path, run)  # m/z written as nominal + 0.1: 40.1 ... 59.1 kept
    cropped = gcms.crop(table, 100.0, 300.0, 40.0, 60.0)
    assert cropped["rt_s"].between(100.0, 300.0).all()
    assert cropped["mz"].dropna().between(40.0, 60.0).all()
    binned = gcms.bin_mz(cropped, "nominal", None)
    assert set(binned["mz"].dropna()) == set(range(40, 60))
    # summing into bins keeps every scan's total
    assert np.allclose(
        binned.groupby("scan")["intensity"].sum(), cropped.groupby("scan")["intensity"].sum()
    )
    # two points of one scan in the same bin are added
    two = table.iloc[:0].copy()
    two.loc[0] = [0, 1.0, 43.0, 1.0]
    two.loc[1] = [0, 1.0, 43.3, 2.0]
    assert gcms.bin_mz(two, "nominal", None)["intensity"].tolist() == [3.0]
    assert gcms.bin_value(np.array([43.04, 43.15]), "width", 0.1).tolist() == [43.0, 43.1]


def test_asls_recovers_a_known_baseline() -> None:
    from breathlab.preprocess import gcms

    t = np.linspace(0, 1, 2000)
    baseline = 100 + 300 * t + 80 * np.sin(np.pi * t)
    peaks = 5000 * np.exp(-0.5 * ((t - 0.3) / 0.004) ** 2) + 3000 * np.exp(
        -0.5 * ((t - 0.7) / 0.003) ** 2
    )
    fitted = gcms.asls(baseline + peaks, lam=1e7, p=0.001, iterations=10)
    away = (np.abs(t - 0.3) > 0.03) & (np.abs(t - 0.7) > 0.03)
    assert np.max(np.abs(fitted - baseline)[away]) < 5.0  # 5 of 100-500
    corrected = baseline + peaks - fitted
    area = np.trapezoid(corrected, t)
    true = np.trapezoid(peaks, t)
    assert abs(area - true) / true < 0.02


def test_baseline_step_function_on_a_run(tmp_path: Path) -> None:
    from breathlab.preprocess import gcms

    run = simulate([PEAK], rt_range=(60.0, 360.0), drift=600.0)
    binned = gcms.bin_mz(_table(tmp_path, run), "nominal", None)
    corrected, negative = gcms.baseline_correct(binned, 1e6, 0.001, 10, True)
    assert negative > 0  # noise-free baseline: fitted from below and above
    assert (corrected["intensity"] >= 0).all()
    edges = np.array([200.0, 280.0])
    area = gcms.grid_areas(corrected, "rt_s", edges, np.array([43.0, 58.0, 70.0]))[0]
    from synth.gcms import peak_area

    assert area[0] == pytest.approx(peak_area(PEAK, 43), rel=0.03)
    assert area[1] == pytest.approx(peak_area(PEAK, 58), rel=0.03)
    assert area[2] < 0.01 * area[0]  # an ion without a peak: baseline removed


def test_retention_index_between_alkanes(tmp_path: Path, run) -> None:
    from breathlab.preprocess import gcms

    table = _table(tmp_path, run)
    out, dropped = gcms.retention_index(table, [8, 9, 10], [100.0, 200.0, 350.0])
    assert out["rt_s"].between(100.0, 350.0).all()
    assert dropped == table["scan"].nunique() - out["scan"].nunique() > 0
    ri = out.groupby("scan").first()
    at = dict(zip(ri["rt_s"], ri["ri"], strict=True))
    assert at[150.0] == pytest.approx(850.0)  # half way between C8 and C9
    assert at[275.0] == pytest.approx(950.0)
    assert gcms.check_alkanes([8], [100.0]) == ["needs at least two alkanes"]
    assert gcms.check_alkanes([8, 9], [200.0, 100.0]) == [
        "retention times must rise with the carbon number"
    ]


def test_ptw_finds_a_known_shift_and_stretch(tmp_path: Path) -> None:
    from breathlab.preprocess import gcms

    compounds = [
        Compound(150.0, 2.0, {43: 1.0}),
        Compound(300.0, 2.0, {57: 1.0}),
        Compound(450.0, 2.0, {71: 1.0}),
    ]
    reference = simulate(compounds, baseline=0.0, drift=0.0)
    moved = simulate(compounds, baseline=0.0, drift=0.0, shift=6.0, stretch=1.01)
    ref_table, smp_table = _table(tmp_path, reference, "a.cdf"), _table(tmp_path, moved, "b.cdf")
    warp = gcms.fit_warp(gcms.tic(smp_table), gcms.tic(ref_table), 2)
    aligned, shift = gcms.apply_warp(smp_table, warp)
    assert shift > 6.0  # beyond the outer peaks the warp is extrapolated
    for c in compounds:
        trace = aligned[aligned["mz"] == next(iter(c.ions)) + 0.1]
        apex = trace.loc[trace["intensity"].idxmax(), "rt_s"]
        assert apex == pytest.approx(c.rt_s, abs=0.6)  # within about one scan


@pytest.mark.parametrize("seed", [56, 59])
def test_ptw_quadratic_is_never_worse_than_linear(seed: int) -> None:
    """Runs with a curved shift in which a quadratic warp fitted at once ended far from the
    linear optimum (squared difference 0.26 and 0.40 instead of 0.05 and 0.06)."""
    from breathlab.preprocess import gcms

    def trace(centres: np.ndarray, heights: np.ndarray) -> np.ndarray:
        return (heights * np.exp(-0.5 * ((t[:, None] - centres) / 1.5) ** 2)).sum(axis=1)

    def difference(warp: gcms.Warp) -> float:
        a, b = np.interp(warp(t), t, moved), reference
        return float(np.sum((a / np.linalg.norm(moved) - b / np.linalg.norm(b)) ** 2))

    rng = np.random.default_rng(seed)
    t = np.arange(60.0, 660.0, 0.5)
    centres = np.sort(rng.uniform(90, 630, 14))
    heights = rng.lognormal(0, 1, 14)
    u = (centres - 60) / 600
    shifted = centres + rng.uniform(-8, 8) + rng.uniform(-10, 10) * u + rng.uniform(-14, 14) * u * u
    reference = trace(centres, heights)
    moved = trace(shifted, heights * rng.lognormal(0, 0.2, 14))
    linear, quadratic = (gcms.fit_warp((t, moved), (t, reference), order) for order in (1, 2))
    assert difference(quadratic) < 0.2 * difference(linear)
    before = gcms.tic_agreement((t, moved), (t, reference))
    after = gcms.tic_agreement((t, moved), (t, reference), quadratic)
    assert before < 0.5 and after > 0.99


def test_a_new_step_version_does_not_reuse_the_files_per_run(
    tmp_path: Path, write_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    from breathlab import paths
    from breathlab.preprocess.gcms_steps import GcmsAlign
    from breathlab.runner import execute_run

    root = study(tmp_path, n=2)
    reference = write_andi(tmp_path / "ref.cdf", simulate([PEAK, STANDARD, MARKER], seed=99))
    steps = f"""    - {{id: measurements, step: ingest.measurements}}
    - {{id: signals, step: ingest.signals}}
    - {{id: align, step: gcms.align, params: {{reference: {reference}}}}}"""
    for version, files in (("2", 2), ("2", 2), ("3", 4)):
        monkeypatch.setattr(GcmsAlign, "version", version)
        assert execute_run(write_config(config(root, steps))).state == "done"
        assert len(list((paths.cache_dir() / "signals_derived").rglob("*.parquet"))) == files


def test_grid_cells_and_targeted_windows_integrate_peaks(tmp_path: Path, run) -> None:
    from synth.gcms import peak_area

    from breathlab.preprocess import gcms

    clean = simulate([PEAK], rt_range=(60.0, 360.0), baseline=0.0, drift=0.0)
    table = gcms.bin_mz(_table(tmp_path, clean), "nominal", None)
    areas = gcms.grid_areas(table, "rt_s", np.array([60.0, 230.0, 250.0, 360.0]), np.array([43.0]))
    assert areas[1, 0] == pytest.approx(peak_area(PEAK, 43), rel=1e-3)  # +- 5 sigma
    assert areas[0, 0] + areas[2, 0] < 1e-3 * areas[1, 0]
    target = gcms.target_areas(
        table, "rt_s", np.array([58.0, 99.0]), np.array([240.0, 240.0]), np.array([10.0, 10.0])
    )
    assert target[0] == pytest.approx(peak_area(PEAK, 58), rel=1e-3)
    assert target[1] == 0.0


# --- whole runs --------------------------------------------------------------------------
MARKER = Compound(400.0, 2.0, {71: 1.0, 85: 0.4}, 4.0e4)  # only in cases
STANDARD = Compound(300.0, 2.0, {96: 1.0}, 2.0e4)  # internal standard, every run
ALKANE_RT = [120.0, 260.0, 420.0, 560.0]  # C8 ... C11


def study(tmp_path: Path, n: int = 12, shift: float = 0.0) -> Path:
    import pandas as pd

    root = tmp_path / "data"
    labels = []
    for i in range(n):
        case = i % 2 == 0
        compounds = [PEAK, STANDARD, *([MARKER] if case else [])]
        run = simulate(compounds, noise=5.0, seed=i, shift=shift * (i % 3))
        write_andi(root / f"P{i:03d}.cdf", run)
        labels.append({"Sample": f"P{i:03d}", "Group": "case" if case else "control"})
    pd.DataFrame(labels).to_csv(tmp_path / "labels.csv", index=False)
    return root


def config(root: Path, steps: str, use: str = "") -> str:
    return f"""
name: gc
sources:
  - id: gc
    root: {root}
    reader: andi_ms
    include: "**/*.cdf"
    layouts: ["**/{{subject_id}}.cdf"]
    constants: {{modality: gcms}}
tables:
  - question: q
    path: {root.parent / "labels.csv"}
    key: {{subject_id: Sample}}
    labels: {{group: Group}}
cohorts:
  q: {{auto_from: group}}
contrasts:
  - {{name: case_vs_control, case: [q.case], control: [q.control], role: headline}}
pipeline:
{use}
  steps:
{steps}
"""


def test_standard_gcms_template_runs_end_to_end(tmp_path: Path, write_config) -> None:
    from breathlab.runner import execute_run

    root = study(tmp_path)
    steps = """    - {id: crop, params: {rt_min: 90, mz_min: 35, mz_max: 120}}
    - {id: baseline, params: {lam: 1.0e6, p: 0.001}}
    - {id: grid, params: {start: 90, end: 660, width: 10, mz_min: 35, mz_max: 120}}
    - {id: data, params: {contrast: case_vs_control}}"""
    text = config(root, steps, "  use: [template:standard_gcms, template:smoke]")
    outcome = execute_run(write_config(text))
    log = (outcome.run.logs / "run.log").read_text(encoding="utf-8")
    assert outcome.state == "done", log
    assert "GC-MS runs selected: 12" in log
    assert "GC-MS m/z bins (nominal): " in log
    assert "GC-MS grid: 12 runs x 4902 cells (57 x 86 m/z)" in log
    report = "".join(p.read_text(encoding="utf-8") for p in outcome.run.shareable.rglob("*.html"))
    assert "GC-MS raw data, each run on its own" in report
    assert "asymmetric least squares (lambda 1e+06, p 0.001, 10 iterations)" in report
    assert "Eilers PHC, Boelens HFM" in report  # the step's citation


def test_required_values_are_asked_for(tmp_path: Path, write_config) -> None:
    from breathlab.config.errors import ConfigError
    from breathlab.runner import execute_run

    root = study(tmp_path, n=2)
    text = config(root, "    []", "  use: template:gcms_preprocessing")
    with pytest.raises(ConfigError) as error:
        execute_run(write_config(text))
    for value in ("baseline", "lam", "grid", "width"):
        assert value in str(error.value)


def test_align_retention_index_targeted_and_internal_standard(tmp_path: Path, write_config) -> None:
    import pandas as pd

    from breathlab.runner import execute_run

    root = study(tmp_path, n=6, shift=4.0)  # runs moved by 0, 4 and 8 s
    reference = write_andi(
        tmp_path / "reference" / "ref.cdf", simulate([PEAK, STANDARD, MARKER], seed=99)
    )
    alkanes = tmp_path / "alkanes.csv"
    pd.DataFrame({"carbon_number": [8, 9, 10, 11], "rt_s": ALKANE_RT}).to_csv(alkanes)
    # RI of the peaks on the reference axis: 240 s -> 885.7, 300 -> 927.5, 400 -> 987.5
    positions = tmp_path / "positions.csv"
    pd.DataFrame(
        {
            "name": ["peak43", "marker71", "standard96"],
            "mz": [43, 71, 96],
            "centre": [885.7, 987.5, 927.5],
            "half_width": [6.0, 6.0, 6.0],
        }
    ).to_csv(positions, index=False)
    steps = f"""    - {{id: measurements, step: ingest.measurements}}
    - {{id: signals, step: ingest.signals}}
    - {{id: select, step: gcms.select}}
    - {{id: align, step: gcms.align, params: {{reference: {reference}}}}}
    - {{id: crop, step: gcms.crop, params: {{rt_min: 90}}}}
    - {{id: bin, step: gcms.bin}}
    - {{id: baseline, step: gcms.baseline, params: {{lam: 1.0e6, p: 0.001}}}}
    - {{id: ri, step: gcms.retention_index, params: {{alkanes: {alkanes}}}}}
    - {{id: targets, step: gcms.targeted, params: {{positions: {positions}, axis: ri}}}}
    - {{id: standard, step: features.internal_standard, params: {{feature: standard96}}}}
    - {{id: export, step: features.export}}"""
    outcome = execute_run(write_config(config(root, steps)))
    log = (outcome.run.logs / "run.log").read_text(encoding="utf-8")
    assert outcome.state == "done", log
    assert "GC-MS alignment (PTW, order 2) to an external reference: 6 run(s)" in log
    assert "correlation with the reference: median" in log
    assert "lower than before in 0 run(s)" in log
    private = "".join(p.read_text(encoding="utf-8") for p in outcome.run.private.rglob("*.log"))
    assert private.count("after the alignment") == 6 and "after the alignment" not in log
    assert "GC-MS retention index: 6 run(s), 1 alkane table(s)" in log
    assert "GC-MS targeted: 6 runs x 3 positions" in log
    exported = next((outcome.run.private / "nodes").glob("export*/features.parquet"))
    frame = pd.read_parquet(exported)
    values = frame.filter(items=["peak43", "marker71"])
    assert list(values.columns) == ["peak43", "marker71"]  # the standard is removed
    from synth.gcms import peak_area

    # areas relative to the standard, after alignment of the moved runs
    expected = peak_area(PEAK, 43) / peak_area(STANDARD, 96)
    assert np.allclose(values["peak43"], expected, rtol=0.05)
    marker = values["marker71"].to_numpy()
    assert (np.sort(marker)[3:] > 0.5 * peak_area(MARKER, 71) / peak_area(STANDARD, 96)).all()
    assert (np.sort(marker)[:3] < 0.05 * marker.max()).all()


def test_order_rules(tmp_path: Path, write_config) -> None:
    from breathlab.runner import execute_run

    root = study(tmp_path, n=2)
    head = """    - {id: measurements, step: ingest.measurements}
    - {id: signals, step: ingest.signals}
    - {id: select, step: gcms.select}"""
    cases = {
        "baseline before bin": "    - {id: b, step: gcms.baseline, params: {lam: 1.0e6, p: 0.01}}",
        "grid on ri without index": "    - {id: bin, step: gcms.bin}\n"
        "    - {id: g, step: gcms.grid, params: {axis: ri, start: 800, end: 900, width: 10, "
        "mz_min: 40, mz_max: 50}}",
    }
    messages = {
        "baseline before bin": "needs runs in m/z bins",
        "grid on ri without index": "axis 'ri' needs gcms.retention_index",
    }
    for name, steps in cases.items():
        outcome = execute_run(write_config(config(root, f"{head}\n{steps}"), f"{name[:4]}.yaml"))
        assert outcome.state == "failed"
        message = (outcome.run.private / "errors" / f"{outcome.error_id}.txt").read_text(
            encoding="utf-8"
        )
        assert messages[name] in message, message


def test_a_changed_alkane_table_reaches_the_cached_grid(tmp_path: Path, write_config) -> None:
    """Same path, new content: the steps after the retention index are computed again."""
    import pandas as pd

    from breathlab.runner import execute_run

    root = study(tmp_path, n=2)
    alkanes = tmp_path / "alkanes.csv"
    steps = f"""    - {{id: measurements, step: ingest.measurements}}
    - {{id: signals, step: ingest.signals}}
    - {{id: select, step: gcms.select}}
    - {{id: bin, step: gcms.bin}}
    - {{id: ri, step: gcms.retention_index, params: {{alkanes: {alkanes}}}}}
    - {{id: grid, step: gcms.grid, params: {{axis: ri, start: 800, end: 1100, width: 300,
        mz_min: 43, mz_max: 43}}}}
    - {{id: export, step: features.export}}"""
    path = write_config(config(root, steps))

    def area() -> float:
        outcome = execute_run(path)
        assert outcome.state == "done"
        exported = next((outcome.run.private / "nodes").glob("export*/features.parquet"))
        return float(pd.read_parquet(exported).iloc[0, 1])

    pd.DataFrame({"carbon_number": [8, 9, 10, 11], "rt_s": ALKANE_RT}).to_csv(alkanes)
    first = area()  # the peak at 240 s (RI 885.7) is inside RI 800 - 1100
    moved = [60.0, 70.0, 80.0, 90.0]  # now 240 s is outside: only baseline in the cell
    pd.DataFrame({"carbon_number": [8, 9, 10, 11], "rt_s": moved}).to_csv(alkanes)
    second = area()  # a cached grid would repeat the first value
    assert second < 0.05 * first


def test_the_alignment_log_does_not_count_rounding_as_a_worse_fit():
    """A run that is the reference itself has the correlation 1 before and after, apart
    from the last digit, which depends on the computer."""
    from types import SimpleNamespace

    from breathlab.preprocess.gcms_steps import log_alignment

    lines: list[str] = []
    ctx = SimpleNamespace(
        log=SimpleNamespace(info=lambda text, *values: lines.append(text % values)),
        private=lambda text: None,
    )
    infos = [
        {"shift": 0.0, "before": 1.0, "after": np.nextafter(1.0, 0.0)},
        {"shift": 5.0, "before": 0.6, "after": 0.98},
        {"shift": 3.0, "before": 0.90, "after": 0.89},
    ]
    log_alignment("GC-MS", 2, ["P_001", "P_002", "P_003"], infos, ctx)
    assert "lower than before in 1 run(s)" in lines[1]
