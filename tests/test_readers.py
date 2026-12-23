from datetime import datetime
from pathlib import Path

import pytest
from synth.mzml import mzml_text, write_mzml
from synth.nos import SENSORS, nos_text, write_nos

from breathlab.io.formats.library import resolve_reader
from breathlab.io.readers import ReaderError, get_reader
from breathlab.io.readers.mzml import bundled_obo_version, header_info


def nos_reader():
    """``reader: nos`` - the shipped description since M11 part F."""
    cls = resolve_reader("nos")
    assert cls is not None and get_reader("nos") is None  # no coded reader any more
    return cls()


def mzml_reader(**params):
    return get_reader("mzml")(**params)  # type: ignore[misc]


@pytest.mark.parametrize(
    ("version", "device", "width"), [("2.3", "AIRSENSE", 16), ("2.1", "DEVB", 18)]
)
def test_nos_versions(tmp_path: Path, version: str, device: str, width: int) -> None:
    path = write_nos(tmp_path / "a.nos", version=version, device=device)
    result = nos_reader().read(path)
    header = result.header
    assert header["file_version"] == version
    assert header["sensors"] == list(SENSORS)
    assert header["acquired_at"] == datetime(2024, 3, 12, 10, 15)
    assert header["device_id"] == "12345" and header["firmware"] == "V1.2.3"
    assert result.warnings == []
    structure = nos_reader().describe(path)
    assert structure["data_columns"] == width  # channels (+ unnamed) + flag + t
    assert structure["data_rows"] == 60 and structure["zero_point_rows"] == 1
    assert structure["variant"] == version
    # strip() would lose the unnamed DEVB rows
    assert structure["unnamed_channels"] == (2 if device == "DEVB" else 0)
    assert structure["header_fields_found"] == [
        "acquired_at",
        "device_id",
        "firmware",
        "file_version",
    ]
    assert list(result.signal.columns) == ["t_s", "sensor", "value", "zero_point"]
    assert len(result.signal) == 60 * len(SENSORS)
    assert result.signal.groupby("t_s")["zero_point"].first().tolist() == [True] + [False] * 59
    zero = result.signal[result.signal["t_s"] == 0]["value"]
    assert (zero == 1.0).all()
    assert header["baseline_ohm_W1C"] > 0
    assert header["n_rows"] == 60


def test_nos_lf_line_endings_and_cp1252(tmp_path: Path) -> None:
    text = nos_text().replace("\r\n", "\n").replace("synthetic file", "Messung grün")
    path = tmp_path / "lf.nos"
    path.write_bytes(text.encode("cp1252"))
    result = nos_reader().read(path)
    assert result.header["n_rows"] == 60 and result.warnings == []
    assert "Comment" in nos_reader().describe(path)["sections"]


def test_nos_warnings(tmp_path: Path) -> None:
    path = write_nos(
        tmp_path / "w.nos", version="9.9", channels_declared=3, zero_flag=False, device_info=None
    )
    _header, found = nos_reader().read_header(path)
    warnings = " | ".join(found)
    assert "unknown file version" in warnings
    assert "declares 3 channels" in warnings
    assert "not flagged as zero point" in warnings
    assert "no DeviceInfo" in warnings
    assert nos_reader().describe(path)["variant"] == "unknown"  # not the file's value
    no_start = write_nos(tmp_path / "s.nos", data_start_line=False)
    assert "no start-time line" in " ".join(nos_reader().read_header(no_start)[1])


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda t: t.replace("[Data]", "[Daten]"), "no \\[Data\\]"),
        (lambda t: t.replace("[Channels]", "[Kanäle]"), "no \\[Channels\\]"),
        (lambda t: t.split("[Data]")[0] + "[Data]\r\n; 12.03.2024 10:15:00\r\n", "no rows"),
        (lambda t: t.replace("\t0\t59", "\t59"), "different column counts"),
        (lambda t: t.replace("\t1\t0\r\n", "\tx\t0\r\n", 1), "non-numeric"),
    ],
)
def test_nos_malformed(tmp_path: Path, mutate, message: str) -> None:
    path = tmp_path / "bad.nos"
    path.write_bytes(mutate(nos_text()).encode("utf-8"))
    with pytest.raises(ReaderError, match=message):
        nos_reader().read(path)


def test_nos_truncated_columns(tmp_path: Path) -> None:
    lines = nos_text().split("\r\n")
    start = lines.index("[Data]") + 2
    end = lines.index("[Result]") - 1
    for i in range(start, end):
        lines[i] = "\t".join(lines[i].split("\t")[:5])
    path = tmp_path / "trunc.nos"
    path.write_bytes("\r\n".join(lines).encode())
    with pytest.raises(ReaderError, match="fewer than"):
        nos_reader().read(path)


def test_nos_unreadable(tmp_path: Path) -> None:
    with pytest.raises(ReaderError, match="cannot read"):
        nos_reader().read(tmp_path / "missing.nos")


def test_mzml_import_rules(tmp_path: Path) -> None:
    path = write_mzml(
        tmp_path / "r.mzML", n_scans=50, breath=(20, 40), empty_scans=(3, 4), weak_scans=(10,)
    )
    result = mzml_reader().read(path)
    signal = result.signal
    assert list(signal.columns) == ["spec_id", "time", "tic", "mz", "intensity", "intensity_norm"]
    assert result.header["n_ms1_scans"] == 48  # two empty scans removed, not counted
    assert 10 - 2 not in set(signal["spec_id"])  # weak scan keeps its number, no rows
    assert signal["spec_id"].max() == 47
    assert (signal["intensity"] >= 50).all()
    sums = signal.groupby("spec_id")["intensity_norm"].sum()
    assert sums.round(9).eq(1.0).all()
    assert result.header["acquired_at"] is not None


def test_mzml_cutoff_parameter_and_peakless_run(tmp_path: Path) -> None:
    path = write_mzml(tmp_path / "r.mzML", n_scans=20, breath=(5, 15))
    low = mzml_reader(tic_cutoff=0).read(path).signal
    high = mzml_reader(tic_cutoff=500).read(path).signal
    assert len(low) > len(high)
    nothing = mzml_reader(tic_cutoff=1e12).read(path)
    assert nothing.signal.empty
    assert "no peak" in nothing.warnings[0]


def test_mzml_header(tmp_path: Path) -> None:
    path = write_mzml(tmp_path / "r.mzML", n_scans=5, start="2024-03-12T09:15:00Z", source="x.wiff")
    info = header_info(path)
    assert info["n_spectra"] == 5 and info["source_file"] == "x.wiff"
    assert info["acquired_at"].tzinfo is None
    bare = write_mzml(tmp_path / "b.mzML", n_scans=5, start=None, with_count=False)
    header, warnings = mzml_reader().read_header(bare)
    assert header["acquired_at"] is None and len(warnings) == 2


def test_mzml_malformed(tmp_path: Path) -> None:
    path = tmp_path / "broken.mzML"
    path.write_text(mzml_text(n_scans=5)[:-400], encoding="utf-8")
    with pytest.raises(ReaderError):
        mzml_reader().read(path)


def test_mzml_never_downloads_ontology(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import urllib.request

    def refuse(*args, **kwargs):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(urllib.request, "urlretrieve", refuse)
    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    text = mzml_text(n_scans=5).replace('version="4.1.0"', 'version="9.99.0"')
    path = tmp_path / "v.mzML"
    path.write_text(text, encoding="utf-8")
    assert not mzml_reader().read(path).signal.empty
    assert bundled_obo_version() is not None


def test_unreadable_file_is_excluded_not_fatal(tmp_path: Path) -> None:
    """Default: a corrupt file is excluded and counted; resolve.unreadable=error stops."""
    import yaml

    from breathlab.config import load_config
    from breathlab.metadata import build_measurements

    data = tmp_path / "data"
    write_nos(data / "P_01_1.nos", seed=1)
    write_nos(data / "P_02_1.nos", seed=2)
    (data / "P_03_1.nos").write_bytes(b"not a nos file")
    raw = {
        "name": "u",
        "project": {"name": "u"},
        "sources": [
            {
                "id": "s",
                "root": str(data),
                "reader": "nos",
                "include": ["**/*.nos"],
                "layouts": ["**/P_{subject_id}_{replicate:\\d+}.nos"],
                "from_header": ["acquired_at"],
            }
        ],
        "pipeline": {"use": "template:demo"},
    }
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump(raw), encoding="utf-8")
    m = build_measurements(load_config(cfg).config, hash_files=False)
    assert len(m.table) == 2 and m.errors.empty
    assert m.summary()["sources"]["s"]["excluded_by_reason"] == {"unreadable": 1}
    raw["resolve"] = {"unreadable": "error"}
    cfg.write_text(yaml.safe_dump(raw), encoding="utf-8")
    m = build_measurements(load_config(cfg).config, hash_files=False)
    assert list(m.errors["kind"]) == ["unreadable"]


def test_duplicates_distinguish_identical_copies(tmp_path: Path) -> None:
    """keep_latest: a byte-identical copy is not a lost measurement (no review flag)."""
    import shutil

    import yaml

    from breathlab.config import load_config
    from breathlab.metadata import build_measurements

    data = tmp_path / "data"
    write_nos(data / "a" / "P_01_1.nos", seed=1)
    (data / "b").mkdir()
    shutil.copy(data / "a" / "P_01_1.nos", data / "b" / "P_01_1.nos")  # copy
    write_nos(data / "a" / "P_02_1.nos", seed=2)
    write_nos(data / "b" / "P_02_1.nos", seed=3)  # other measurement, same ID
    raw = {
        "name": "d",
        "project": {"name": "d"},
        "sources": [
            {
                "id": "s",
                "root": str(data),
                "reader": "nos",
                "include": ["**/*.nos"],
                "layouts": ["**/P_{subject_id}_{replicate:\\d+}.nos"],
                "from_header": ["acquired_at"],
            }
        ],
        "resolve": {"duplicates": "keep_latest"},
        "pipeline": {"use": "template:demo"},
    }
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump(raw), encoding="utf-8")
    m = build_measurements(load_config(cfg).config, hash_files=True)
    assert len(m.table) == 2
    kinds = m.issues["kind"].value_counts().to_dict()
    assert kinds.get("identical_copy") == 1 and kinds.get("superseded") == 1
    assert kinds.get("review", 0) <= 1  # only the genuinely different file can be flagged


# --- mzXML (dev log M13) ---------------------------------------------------------------
def mzxml_text(scans, *, precision: int = 32, compress: bool = False, nested: bool = False) -> str:
    """A minimal mzXML run; ``scans``: (ms level, seconds, m/z list, intensity list)."""
    import base64
    import zlib

    import numpy as np

    parts = [
        '<?xml version="1.0" encoding="ISO-8859-1"?>',
        '<mzXML xmlns="http://sashimi.sourceforge.net/schema_revision/mzXML_3.2">',
        f'<msRun scanCount="{len(scans)}" startTime="PT0S" endTime="PT60S">',
        '<parentFile fileName="synthetic.raw" fileType="RAWData" fileSha1="0"/>',
    ]
    open_ms1 = False  # nested: an MS1 scan stays open so that MSn scans sit inside it
    for number, (level, seconds, mz, intensity) in enumerate(scans, 1):
        pairs = np.empty(2 * len(mz), dtype=">f4" if precision == 32 else ">f8")
        pairs[0::2], pairs[1::2] = mz, intensity
        payload = pairs.tobytes()
        if compress:
            payload = zlib.compress(payload)
        kind = 'compressionType="zlib"' if compress else 'compressionType="none"'
        if open_ms1 and level == 1:
            parts.append("</scan>")
            open_ms1 = False
        parts.append(
            f'<scan num="{number}" msLevel="{level}" peaksCount="{len(mz)}" '
            f'retentionTime="PT{seconds}S">'
            f'<peaks precision="{precision}" byteOrder="network" contentType="m/z-int" {kind}>'
            f"{base64.b64encode(payload).decode()}</peaks>"
        )
        if nested and level == 1:
            open_ms1 = True
        else:
            parts.append("</scan>")
    if open_ms1:
        parts.append("</scan>")
    parts += ["</msRun>", "</mzXML>"]
    return "\n".join(parts)


SCANS = [
    (1, 0, [50.0, 60.5, 70.25], [100.0, 10.0, 200.0]),  # 10 is below the cut-off
    (1, 30, [50.0], [20.0]),  # emptied by the cut-off: keeps its number
    (2, 31, [40.0], [500.0]),  # MS2: not read
    (1, 60, [55.5, 61.0], [300.0, 60.0]),
    (1, 90, [], []),  # empty: not counted
]


@pytest.mark.parametrize(("precision", "compress"), [(32, False), (64, False), (64, True)])
def test_mzxml_import_rules(tmp_path: Path, precision: int, compress: bool) -> None:
    path = tmp_path / "run.mzXML"
    path.write_text(mzxml_text(SCANS, precision=precision, compress=compress), encoding="utf-8")
    reader = get_reader("mzxml")()  # type: ignore[misc]
    result = reader.read(path)
    signal = result.signal
    assert list(signal.columns) == ["spec_id", "time", "tic", "mz", "intensity", "intensity_norm"]
    assert signal["spec_id"].tolist() == [0, 0, 2, 2]  # scan 1 kept its number, MS2 is skipped
    assert signal["mz"].tolist() == [50.0, 70.25, 55.5, 61.0]
    assert signal["time"].tolist() == [0.0, 0.0, 1.0, 1.0]  # minutes
    assert signal["tic"].tolist() == [300.0, 300.0, 360.0, 360.0]  # after the cut-off
    assert signal["intensity_norm"].tolist() == pytest.approx([1 / 3, 2 / 3, 300 / 360, 60 / 360])
    assert result.header == {"n_spectra": 5, "source_file": "synthetic.raw", "n_ms1_scans": 3}
    assert result.warnings == []
    low = get_reader("mzxml")(tic_cutoff=5).read(path)  # type: ignore[misc]
    assert len(low.signal) == 6


def test_mzxml_matches_the_mzml_reader_on_the_same_run(tmp_path: Path) -> None:
    """The same synthetic run written as mzML and as mzXML gives the same peak table."""
    import numpy as np

    rng = np.random.default_rng(0)
    scans = []
    for i in range(12):
        mz = np.sort(rng.uniform(40, 300, 8)).round(3)
        scans.append((1, i * 6, mz.tolist(), rng.uniform(0, 400, 8).round(1).tolist()))
    xml = tmp_path / "run.mzXML"
    xml.write_text(mzxml_text(scans, precision=64), encoding="utf-8")
    ml = tmp_path / "run.mzML"
    from synth.mzml import _HEAD, _TAIL, _spectrum

    body = "".join(
        _spectrum(i, seconds / 60, np.array(mz), np.array(intensity))
        for i, (_level, seconds, mz, intensity) in enumerate(scans)
    )
    ml.write_text(
        _HEAD.format(source="x", start="", count=f' count="{len(scans)}"') + body + _TAIL,
        encoding="utf-8",
    )
    a = get_reader("mzxml")().read(xml).signal  # type: ignore[misc]
    b = mzml_reader().read(ml).signal
    import pandas as pd

    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-9)


def test_mzxml_nested_scans_and_problems(tmp_path: Path) -> None:
    from breathlab.io.detect import detect

    nested = tmp_path / "nested.mzXML"
    nested.write_text(mzxml_text(SCANS[:3], nested=True), encoding="utf-8")
    assert get_reader("mzxml")().read(nested).signal["spec_id"].tolist() == [0, 0]  # type: ignore[misc]
    assert detect(nested).reader == "mzxml" and detect(nested).confidence == 1.0
    empty = tmp_path / "empty.mzXML"
    empty.write_text(mzxml_text([(1, 0, [50.0], [1.0])]), encoding="utf-8")
    result = get_reader("mzxml")().read(empty)  # type: ignore[misc]
    assert result.signal.empty and "no peak >= tic_cutoff" in result.warnings[0]
    broken = tmp_path / "broken.mzXML"
    broken.write_text(mzxml_text(SCANS)[:-40], encoding="utf-8")
    with pytest.raises(ReaderError, match="could not be parsed"):
        get_reader("mzxml")().read(broken)  # type: ignore[misc]
    odd = tmp_path / "odd.mzXML"
    odd.write_text(mzxml_text(SCANS).replace('precision="32"', 'precision="16"'), encoding="utf-8")
    with pytest.raises(ReaderError, match="unknown precision"):
        get_reader("mzxml")().read(odd)  # type: ignore[misc]
    with pytest.raises(ReaderError, match="cannot read"):
        get_reader("mzxml")().read(tmp_path / "missing.mzXML")  # type: ignore[misc]
