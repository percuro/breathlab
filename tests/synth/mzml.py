"""Synthetic centroided MS1 mzML runs: background, rise, plateau, decay, sparse bins."""

from __future__ import annotations

import base64
from pathlib import Path

import numpy as np

_HEAD = """<?xml version="1.0" encoding="utf-8"?>
<mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0">
  <cvList count="2">
    <cv id="MS" fullName="PSI-MS" version="4.1.0" URI="https://example.invalid/psi-ms.obo"/>
    <cv id="UO" fullName="Unit Ontology" URI="https://example.invalid/uo.obo"/>
  </cvList>
  <fileDescription>
    <fileContent><cvParam cvRef="MS" accession="MS:1000579" name="MS1 spectrum" value=""/></fileContent>
    <sourceFileList count="1"><sourceFile id="SF1" name="{source}" location="file:///"/></sourceFileList>
  </fileDescription>
  <softwareList count="1"><software id="synth" version="1"/></softwareList>
  <instrumentConfigurationList count="1"><instrumentConfiguration id="IC1"/></instrumentConfigurationList>
  <dataProcessingList count="1"><dataProcessing id="DP1"><processingMethod order="1" softwareRef="synth"/></dataProcessing></dataProcessingList>
  <run id="run1" defaultInstrumentConfigurationRef="IC1"{start}>
    <spectrumList{count} defaultDataProcessingRef="DP1">
"""
_TAIL = """    </spectrumList>
  </run>
</mzML>
"""


def _array(values: np.ndarray, accession: str, name: str) -> str:
    data = base64.b64encode(np.asarray(values, dtype="<f8").tobytes()).decode()
    return (
        f'<binaryDataArray encodedLength="{len(data)}">'
        '<cvParam cvRef="MS" accession="MS:1000523" name="64-bit float" value=""/>'
        '<cvParam cvRef="MS" accession="MS:1000576" name="no compression" value=""/>'
        f'<cvParam cvRef="MS" accession="{accession}" name="{name}" value=""/>'
        f"<binary>{data}</binary></binaryDataArray>"
    )


def _spectrum(index: int, minutes: float, mz: np.ndarray, intensity: np.ndarray) -> str:
    return (
        f'      <spectrum index="{index}" id="scan={index + 1}" defaultArrayLength="{len(mz)}">'
        '<cvParam cvRef="MS" accession="MS:1000511" name="ms level" value="1"/>'
        '<cvParam cvRef="MS" accession="MS:1000127" name="centroid spectrum" value=""/>'
        '<scanList count="1"><cvParam cvRef="MS" accession="MS:1000795" name="no combination" value=""/>'
        f'<scan><cvParam cvRef="MS" accession="MS:1000016" name="scan start time" value="{minutes:.5f}" '
        'unitCvRef="UO" unitAccession="UO:0000031" unitName="minute"/></scan></scanList>'
        '<binaryDataArrayList count="2">'
        + _array(mz, "MS:1000514", "m/z array")
        + _array(intensity, "MS:1000515", "intensity array")
        + "</binaryDataArrayList></spectrum>\n"
    )


def mzml_text(
    *,
    start: str | None = "2024-03-12T09:15:00Z",
    n_scans: int = 240,
    breath: tuple[int, int] = (100, 180),
    n_bins: int = 40,
    seed: int = 0,
    empty_scans: tuple[int, ...] = (),
    weak_scans: tuple[int, ...] = (),
    source: str = "synthetic.wiff",
    with_count: bool = True,
    signal_scale: float = 1.0,
    mz_seed: int | None = None,
) -> str:
    """One run: background, then a breath plateau between ``breath[0]`` and ``breath[1]``.

    ``empty_scans`` have no peak at all (removed by the reader); ``weak_scans`` only
    have peaks below the default cutoff of 50 (kept as TIC 0).
    """
    rng = np.random.default_rng(seed)
    base_mz = np.sort(rng.uniform(30, 300, n_bins))
    if mz_seed is not None:  # the same compounds in every run of a study
        base_mz = np.sort(np.random.default_rng(mz_seed).uniform(30, 300, n_bins))
    background = rng.uniform(60, 400, n_bins)
    breath_gain = rng.uniform(1.0, 8.0, n_bins) * signal_scale
    parts = [
        _HEAD.format(
            source=source,
            start=f' startTimeStamp="{start}"' if start else "",
            count=f' count="{n_scans}"' if with_count else "",
        )
    ]
    for scan in range(n_scans):
        minutes = scan * 0.01
        if scan in empty_scans:
            parts.append(_spectrum(scan, minutes, np.array([]), np.array([])))
            continue
        level = background.copy()
        lo, hi = breath
        if lo <= scan < hi:
            rise = min(1.0, (scan - lo + 1) / 12)
            level = level * (1 + breath_gain * rise)
        elif scan >= hi:
            level = level * (1 + breath_gain * np.exp(-(scan - hi) / 10))
        present = rng.random(n_bins) > 0.15  # sparse bins
        mz = base_mz[present] + rng.normal(0, 0.002, present.sum())
        intensity = level[present] * rng.uniform(0.8, 1.2, present.sum())
        if scan in weak_scans:
            intensity = np.minimum(intensity, 40.0)
        parts.append(_spectrum(scan, minutes, mz, intensity))
    parts.append(_TAIL)
    return "".join(parts)


def write_mzml(path: Path, **kwargs) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(mzml_text(**kwargs), encoding="utf-8")
    return path
