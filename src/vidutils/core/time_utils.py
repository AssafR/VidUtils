"""Shared timestamp formatting and duration parsing."""

import argparse
import math
from datetime import datetime, timedelta


def format_hms(seconds: float, precision: int = 2) -> str:
    units_per_second = 10**precision
    rounded_units = round(seconds * units_per_second)
    duration = timedelta(
        microseconds=abs(rounded_units) * (1_000_000 // units_per_second)
    )
    stamp = datetime(2000, 1, 1) + (duration - timedelta(days=duration.days))
    sign = "-" if rounded_units < 0 else ""
    hours = duration.days * 24 + stamp.hour
    fraction = stamp.strftime("%f")[:precision]
    return f"{sign}{hours:02d}:{stamp:%M:%S}.{fraction}"


def format_time_difference(start_s: float, end_s: float) -> str:
    """Return the difference between two timestamps as HH:MM:SS.sss."""
    return format_hms(end_s - start_s, precision=3)


def parse_duration(value: str) -> float:
    """Parse seconds, MM:SS, or HH:MM:SS into seconds."""
    try:
        parts = [float(part) for part in value.split(":")]
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            f"invalid duration {value!r}; use seconds, MM:SS, or HH:MM:SS"
        ) from error

    if (
        len(parts) not in (1, 2, 3)
        or any(not math.isfinite(part) or part < 0 for part in parts)
    ):
        raise argparse.ArgumentTypeError(
            f"invalid duration {value!r}; use seconds, MM:SS, or HH:MM:SS"
        )
    if len(parts) == 1:
        return parts[0]
    if parts[-1] >= 60 or (len(parts) == 3 and parts[-2] >= 60):
        raise argparse.ArgumentTypeError(
            f"invalid duration {value!r}; minutes and seconds must be below 60"
        )
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    return parts[0] * 3600 + parts[1] * 60 + parts[2]
