"""Synthetic .nos files for the tests: the generator lives in the package (demo data,
dev log M25 A)."""

from breathlab.demo.nos import SENSOR_DESC, SENSORS, SETTINGS, nos_text, write_nos

__all__ = ["SENSORS", "SENSOR_DESC", "SETTINGS", "nos_text", "write_nos"]
