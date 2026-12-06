#!/usr/bin/env python3
"""Analyze composition-control experiments described by a JSON configuration.

Run without arguments to analyze all configured experiments and display the figures.
Use --no-show for a batch run, --group to select groups, and --help for options.
See Composition_Control_Data_Analysis.md for configuration and numerical changes.
"""

from __future__ import annotations

import argparse
import csv
import json
import warnings
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import ttest_ind

HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE / "Composition_Control_Experiments.json"


@dataclass
class Replicate:
    label: str
    time: np.ndarray
    od: np.ndarray
    od_target: np.ndarray
    pump1: np.ndarray
    pump3: np.ndarray | None
    # Source-row mapping for references/phases, independent of cropped OD times.
    sample_rows: np.ndarray | None
    ratio_time: np.ndarray | None
    ratio: np.ndarray | None
    ratio_sample_target: np.ndarray | None
    ratio_target: np.ndarray | None


def positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def load_config(path):
    """Resolve relative data paths against the config, not the working directory."""
    path = Path(path).resolve()
    config = json.loads(path.read_text(encoding="utf-8"))
    config["data_dir"] = (path.parent / config["data_dir"]).resolve()
    if "npy_data_dir" in config:
        config["npy_data_dir"] = (path.parent / config["npy_data_dir"]).resolve()
    positive_integer(config["facs_step_rows"], "facs_step_rows")
    interval = config["facs_interval_minutes"]
    if isinstance(interval, bool) or not np.isfinite(interval) or interval <= 0:
        raise ValueError("facs_interval_minutes must be finite and positive")
    cutoff = config["max_time_minutes"]
    if isinstance(cutoff, bool) or not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("max_time_minutes must be finite and positive")
    groups = config["groups"]
    if not groups or len({g["id"] for g in groups}) != len(groups):
        raise ValueError("The configuration needs groups with unique IDs")
    for group in groups:
        group_cutoff = group.get("max_time_minutes", cutoff)
        if isinstance(group_cutoff, bool) or not np.isfinite(group_cutoff) or group_cutoff <= 0:
            raise ValueError(f'{group["id"]}: max_time_minutes must be finite and positive')
        source = group.get("source", "composition")
        if source not in ("composition", "npy_od"):
            raise ValueError(f'{group["id"]}: unknown source {source!r}')
        if source == "npy_od":
            if "npy_data_dir" not in config:
                raise ValueError("npy_data_dir is required for NPY experiments")
            if not np.isfinite(group["od_reference"]):
                raise ValueError(f'{group["id"]}: od_reference must be finite')
            if group.get("before_after_analysis", False) or "event_row" in group:
                raise ValueError(f'{group["id"]}: NPY regulation does not support event phases')
            rows = None
        else:
            rows = positive_integer(group["rows"], f'{group["id"]}: rows')
            piecewise_reference(rows, group["ratio_reference"])
        before_after = group.get("before_after_analysis", False)
        if not isinstance(before_after, bool):
            raise ValueError(f'{group["id"]}: before_after_analysis must be a boolean')
        if before_after and "event_row" not in group:
            raise ValueError(f'{group["id"]}: event_row is required for before_after_analysis')
        if "event_row" in group:
            event = positive_integer(group["event_row"], "event_row")
            if rows is None or event >= rows:
                raise ValueError(f'{group["id"]}: event_row must be inside the data')
        if "event_row" in group:
            group.setdefault("event_time_minutes", group["event_row"] * interval / config["facs_step_rows"])
            if not np.isfinite(group["event_time_minutes"]) or group["event_time_minutes"] <= 0:
                raise ValueError("event_time_minutes must be finite and positive")
        reps = group["replicates"]
        if not reps or len({r["label"] for r in reps}) != len(reps):
            raise ValueError(f'{group["id"]}: replicate labels must be unique')
        if any(r["label"] == "Average" for r in reps):
            raise ValueError(f'{group["id"]}: replicate label "Average" is reserved')
    return config



def time_series(values, time):
    """Validate observations; keep the last observation at duplicate timestamps."""
    values, time = np.asarray(values, dtype=float), np.asarray(time, dtype=float)
    if (values.ndim != 1 or time.shape != values.shape or len(time) < 2
            or not np.all(np.isfinite(values)) or not np.all(np.isfinite(time))
            or np.any(np.diff(time) < 0)):
        raise ValueError("Expected at least two finite observations in time order")
    keep = np.r_[np.diff(time) > 0, True]
    values, time = values[keep], time[keep]
    if len(time) < 2:
        raise ValueError("Expected at least two distinct timestamps")
    return values, time


def integrate(values, time):
    """Trapezoidal quadrature in minutes (also compatible with NumPy 1.x)."""
    function = getattr(np, "trapezoid", None)
    return (function if function is not None else np.trapz)(values, time)


def control_metrics(values, time, reference, band=0.2, origin=None):
    """Section VI-C: final-20-minute mean, 10-minute dwell, post-rise NRMSE.

    Rise time is resolved at observed timestamps. Consecutive in-band samples
    must span at least ten minutes; linear behavior between observations is
    assumed. No observations are extrapolated. The final-20-minute mean is a
    time average, with an interpolated boundary if necessary. Error integration
    uses trapezoidal quadrature of the sampled squared errors.
    """
    values, time = time_series(values, time)
    if not np.isfinite(reference) or reference <= 0:
        raise ValueError("NRMSE requires a positive, constant reference")
    if not np.isfinite(band) or band <= 0:
        raise ValueError("Rise-time tolerance must be finite and positive")
    origin = time[0] if origin is None else float(origin)
    if not np.isfinite(origin) or origin > time[0]:
        raise ValueError("The window origin must not follow its first observation")
    result = dict(rise_time=np.nan, rise_time_absolute=np.nan,
                  steady_state=np.nan, nrmse=np.nan, steady_state_rmse=np.nan,
                  steady_state_duration=np.nan, status="insufficient_steady_state_history")
    if time[-1] - time[0] < 20 - 1e-9:
        return result
    boundary = time[-1] - 20
    tail_time = np.r_[boundary, time[time > boundary]]
    tail_values = np.r_[np.interp(boundary, time, values), values[time > boundary]]
    steady = float(integrate(tail_values, tail_time) / 20)
    result.update(steady_state=steady, status="rise_not_reached")
    inside = np.abs(values - steady) <= band * abs(steady) + 1e-12
    first = None
    for index, valid in enumerate(inside):
        if not valid:
            first = None
        elif first is None:
            first = index
        if first is not None and time[index] - time[first] >= 10 - 1e-9:
            duration = time[-1] - time[first]
            rmse = float(np.sqrt(integrate((values[first:] - reference) ** 2,
                                          time[first:]) / duration))
            result.update(rise_time=float(time[first] - origin),
                          rise_time_absolute=float(time[first]), nrmse=rmse / reference,
                          steady_state_rmse=rmse, steady_state_duration=float(duration),
                          status="ok")
            break
    return result


def piecewise_reference(rows, changes):
    """Build a reference from [row, value] pairs; a change includes its row."""
    reference = np.empty(rows, dtype=float)
    previous = -1
    if not changes or changes[0][0] != 0:
        raise ValueError("ratio_reference must start at row zero")
    for start, value in changes:
        if (isinstance(start, bool) or not isinstance(start, int)
                or not previous < start < rows or not np.isfinite(value)):
            raise ValueError("Reference rows must increase within the data; values must be finite")
        reference[start:] = value
        previous = start
    return reference


def read_segment(path, start, stop, columns):
    """Read an exclusive row slice and select signals by CSV header name."""
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=float, ndmin=1)
    if not (isinstance(start, int) and isinstance(stop, int) and 0 <= start < stop <= len(data)):
        raise ValueError(f"{path}: invalid row slice [{start}:{stop}] for {len(data)} rows")
    missing = set(columns.values()) - set(data.dtype.names or ())
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    selected = data[start:stop]
    signals = {key: selected[name].copy() for key, name in columns.items()}
    if np.all(signals["pump1"] == 0):
        signals["pump1"] = signals["pump1_fallback"].copy()
    signals.pop("pump1_fallback")
    if any(not np.all(np.isfinite(values)) for values in signals.values()):
        raise ValueError(f"{path}: selected signals contain missing or non-finite data")
    time = signals["time"]
    if np.any(np.diff(time) < 0):
        raise ValueError(f"{path}: timestamps must be nondecreasing")
    signals["time"] = (time - time[0]) / 60.0
    return signals


def read_facs(path, column, count, start=0):
    """Read a window of FACS samples by exact column name, retaining CSV precision.

    Exports may have a descriptive row before the header. Sample order is kept;
    empty rows and footer notes without a File identifier are not samples.
    """
    if isinstance(start, bool) or not isinstance(start, int) or start < 0:
        raise ValueError("FACS start must be a nonnegative sample index")
    positive_integer(count, "FACS sample count")
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        for delimiter in (";", ",", "\t"):
            handle.seek(0)
            reader = csv.reader(handle, delimiter=delimiter)
            for header in reader:
                header = [cell.strip() for cell in header]
                if column in header:
                    break
            else:
                continue
            if header.count(column) != 1:
                raise ValueError(f"{path}: duplicate FACS column {column!r}")
            value_index = header.index(column)
            file_index = header.index("File") if "File" in header else None
            values = []
            sample_index = 0
            for row in reader:
                if not any(cell.strip() for cell in row):
                    continue
                if file_index is not None and (len(row) <= file_index or not row[file_index].strip()):
                    continue
                sample_index += 1
                if sample_index <= start:
                    continue
                value = row[value_index].strip() if len(row) > value_index else ""
                try:
                    percent = float(value)
                except ValueError:
                    raise ValueError(f"{path}: invalid FACS percentage {value!r} at CSV line {reader.line_num}") from None
                if not np.isfinite(percent) or not 0 <= percent < 100:
                    raise ValueError(f"{path}: FACS percentages must be finite and in [0, 100), line {reader.line_num}")
                values.append(percent)
                if len(values) == count:
                    return np.asarray(values, dtype=float)
            raise ValueError(f"{path}: expected {count} FACS samples starting at index {start}, found {len(values)}")
    raise ValueError(f"{path}: missing FACS column {column!r}")


def load_replicate(spec, group, config):
    """Join segments, align FACS samples, then crop all signals by elapsed time."""
    if group.get("source") == "npy_od":
        return load_npy_replicate(spec, group, config)
    parts = []
    for segment in spec["segments"]:
        part = read_segment(
            config["data_dir"] / segment["file"], segment.get("start", 0),
            segment.get("stop", group["rows"]), config["columns"],
        )
        if parts:
            gap = segment.get("join_gap_minutes", 0)
            if not np.isfinite(gap) or gap < 0:
                raise ValueError("join_gap_minutes must be finite and nonnegative")
            part["time"] += parts[-1]["time"][-1] + gap
        parts.append(part)
    if not parts:
        raise ValueError(f'{spec["label"]}: at least one segment is required')
    data = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
    rows = len(data["time"])
    if rows != group["rows"]:
        raise ValueError(f'{spec["label"]}: expected {group["rows"]} rows, got {rows}')
    # Source-row mapping is used only for reference values and phase membership.
    # FACS observations have their own scheduled times, independent of OD logging.
    sample_rows = np.r_[np.arange(0, rows, config["facs_step_rows"]), rows - 1]
    ratio_time = np.arange(len(sample_rows)) * config["facs_interval_minutes"]
    facs = spec["facs"]
    if "sample_indices" in facs:
        indices = np.asarray(facs["sample_indices"])
        if (indices.ndim != 1 or not len(indices) or indices.dtype.kind not in "iu"
                or indices[0] < 0 or indices[-1] >= len(sample_rows) or np.any(np.diff(indices) <= 0)):
            raise ValueError(f'{spec["label"]}: FACS sample_indices must increase within the sampling schedule')
        sample_rows = sample_rows[indices]
        ratio_time = ratio_time[indices]
    cutoff = group.get("max_time_minutes", config["max_time_minutes"])
    facs_mask = ratio_time <= cutoff
    sample_rows, ratio_time = sample_rows[facs_mask], ratio_time[facs_mask]
    reference = piecewise_reference(rows, group["ratio_reference"])
    ratio_sample_target = reference[sample_rows]
    # Crop the two independently sampled signals without dropping the FACS endpoint.
    retained_rows = int(np.searchsorted(data["time"], cutoff, side="right"))
    reference = reference[:retained_rows]
    data = {key: values[:retained_rows] for key, values in data.items()}
    percent = read_facs(config["data_dir"] / facs["file"], config["facs_column"],
                        len(sample_rows), facs.get("start", 0))
    if "note" in spec:
        warnings.warn(f'{group["title"]}, {spec["label"]}: {spec["note"]}', stacklevel=2)
    fraction = percent / 100.0
    # OD cancels in (fraction * OD) / ((1 - fraction) * OD).
    return Replicate(
        label=spec["label"], **data, sample_rows=sample_rows, ratio_time=ratio_time,
        ratio=fraction / (1.0 - fraction),
        ratio_sample_target=ratio_sample_target,
        ratio_target=reference,
    )


def load_npy_replicate(spec, group, config):
    """Load one-minute OD and pump samples without fabricating missing signals."""
    signals = []
    for key in ("od_file", "pump1_file"):
        path = config["npy_data_dir"] / spec[key]
        data = np.load(path, allow_pickle=False)
        if (data.ndim != 1 or len(data) < 2 or data.dtype.kind not in "iuf"
                or not np.all(np.isfinite(data))):
            raise ValueError(f"{path}: expected at least two finite numeric samples")
        signals.append(data.astype(float))
    od, pump1 = signals
    if len(od) != len(pump1):
        raise ValueError(f'{spec["label"]}: OD and pump sample counts do not match')
    start = group.get("sample_start", 0)
    stop = group.get("sample_stop", len(od))
    if (isinstance(start, bool) or not isinstance(start, int) or
            isinstance(stop, bool) or not isinstance(stop, int) or
            not 0 <= start < stop <= len(od)):
        raise ValueError(f'{spec["label"]}: invalid sample slice [{start}:{stop}] for {len(od)} samples')
    od, pump1 = od[start:stop], pump1[start:stop]
    time = np.arange(start, stop, dtype=float)
    mask = time <= group.get("max_time_minutes", config["max_time_minutes"])
    time, od, pump1 = time[mask] - start, od[mask], pump1[mask]
    if len(time) < 2:
        raise ValueError(f'{spec["label"]}: fewer than two samples remain after the time cutoff')
    return Replicate(
        label=spec["label"], time=time, od=od,
        od_target=np.full(len(time), group["od_reference"]), pump1=pump1,
        pump3=None, sample_rows=None, ratio_time=None, ratio=None,
        ratio_sample_target=None, ratio_target=None,
    )


def error_metrics(values, time, reference):
    """RMSE, ISE and ITAE using actual minutes elapsed within this interval."""
    values, time, reference = (np.asarray(x, dtype=float) for x in (values, time, reference))
    if values.ndim != 1 or time.shape != values.shape or reference.shape != values.shape or not len(values):
        raise ValueError("Metrics require nonempty, equally sized one-dimensional arrays")
    if not all(np.all(np.isfinite(x)) for x in (values, time, reference)) or np.any(np.diff(time) < 0):
        raise ValueError("Metrics require finite data and nondecreasing time")
    error = values - reference
    integrate = getattr(np, "trapezoid", None)
    if integrate is None:  # NumPy < 2
        integrate = np.trapz
    return {
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "ise": float(integrate(error ** 2, time)),
        "itae": float(integrate((time - time[0]) * np.abs(error), time)),
    }


def diagnostic_metric_rows(group, replicates):
    """Use the same phase boundaries for both signals and all error measures."""
    rows = []
    for rep in replicates:
        signals = [("OD", np.arange(len(rep.time)), rep.time, rep.od, rep.od_target)]
        if rep.ratio is not None:
            if rep.sample_rows is None or rep.ratio_time is None or rep.ratio_sample_target is None:
                raise ValueError(f"{rep.label}: incomplete ratio data")
            signals.insert(0, ("Ratio", rep.sample_rows, rep.ratio_time, rep.ratio, rep.ratio_sample_target))
        for signal, indices, time, values, reference in signals:
            phases = {"full": np.ones(len(indices), dtype=bool)}
            if group.get("before_after_analysis", False):
                phases.update(before=indices < group["event_row"], after=indices >= group["event_row"])
            for phase, mask in phases.items():
                if not np.any(mask):
                    raise ValueError(f'{group["id"]}, {rep.label}: no {signal} samples in {phase}')
                rows.append({
                    "group": group["id"], "scenario": group["scenario"],
                    "controller": group["controller"], "replicate": rep.label,
                    "signal": signal, "phase": phase, "samples": int(mask.sum()),
                    **error_metrics(values[mask], time[mask], reference[mask]),
                })
    return rows


def average_trajectory(replicates, time_attr, value_attr):
    """Instant-by-instant mean of the replicates on a common time grid.

    Sample counts and timestamps differ slightly between replicates, so each one
    is interpolated at the first replicate's times within the common interval.
    """
    times = [getattr(rep, time_attr) for rep in replicates]
    start, stop = max(t[0] for t in times), min(t[-1] for t in times)
    grid = times[0][(times[0] >= start) & (times[0] <= stop)]
    if len(grid) < 2:
        raise ValueError(f"{value_attr}: replicates do not overlap in time")
    mean = np.mean([np.interp(grid, getattr(rep, time_attr), getattr(rep, value_attr))
                    for rep in replicates], axis=0)
    return grid, mean


def metric_rows(group, replicates, band=0.2):
    """Compute manuscript metrics independently for each biological replicate.

    Tracking experiments evaluate both outputs in each reference window.
    Robustness evaluates before/after windows independently. A boundary sample
    belongs to the new window; the previous window ends at its last observation.
    """
    rows = []
    for rep in replicates:
        signals = [("OD", np.arange(len(rep.time)), rep.time, rep.od, rep.od_target)]
        if rep.ratio is not None:
            signals.insert(0, ("Ratio", rep.sample_rows, rep.ratio_time,
                               rep.ratio, rep.ratio_sample_target))
        for signal, indices, time, values, reference in signals:
            reference_source = "recorded" if signal == "OD" else "configured"
            if signal == "OD" and "od_reference" in group:
                desired = float(group["od_reference"])
                if not np.allclose(reference, desired, rtol=0, atol=1e-10):
                    warnings.warn(f'{group["id"]}, {rep.label}: evaluating OD against manuscript '
                                  f'reference {desired}; recorded setpoint differs at '
                                  f'{np.count_nonzero(reference != desired)} sample(s)', stacklevel=2)
                reference = np.full(len(time), desired)
                reference_source = "configured manuscript reference"
            windows = [("full", np.ones(len(time), dtype=bool), float(time[0]))]
            if group.get("before_after_analysis", False) or group["scenario"].endswith("_tracking"):
                event_row = group["event_row"]
                if group["scenario"] == "od_tracking" and signal == "OD":
                    changes = np.flatnonzero(np.abs(np.diff(reference)) > 1e-10) + 1
                    if len(changes) != 1:
                        raise ValueError("OD tracking requires exactly one recorded setpoint change")
                    event_row = int(changes[0])
                event_time = (group["event_time_minutes"] if signal == "Ratio" else
                              float(rep.time[event_row]))
                names = (("before", "after") if group.get("before_after_analysis", False)
                         else ("reference 1", "reference 2"))
                windows = [(names[0], indices < event_row, float(time[0])),
                           (names[1], indices >= event_row, event_time)]
            for phase, mask, origin in windows:
                if mask.sum() < 2:
                    raise ValueError(f'{group["id"]}, {rep.label}: too few {signal} samples in {phase}')
                target = reference[mask]
                if not np.allclose(target, target[0], rtol=0, atol=1e-10):
                    raise ValueError(f'{group["id"]}, {rep.label}: reference changes inside {signal} {phase}')
                rows.append(dict(group=group["id"], scenario=group["scenario"],
                                 controller=group["controller"], replicate=rep.label,
                                 signal=signal, phase=phase, samples=int(mask.sum()),
                                 window_start=origin, first_observation=float(time[mask][0]),
                                 window_end=float(time[mask][-1]), reference=float(target[0]),
                                 reference_source=reference_source,
                                 **control_metrics(values[mask], time[mask], float(target[0]), band, origin)))
    return rows


def replicate_summaries(rows):
    """Keep window results and add equal-weight tracking means within replicates.

    Both windows must meet the criterion; missing windows are never silently
    dropped. These averages are a reporting convention, not a pooled integral.
    """
    fields = ("group", "scenario", "controller", "replicate", "signal", "phase",
              "rise_time", "nrmse", "status")
    summaries = [{key: row[key] for key in fields} for row in rows]
    tracking = {}
    for row in rows:
        if row["scenario"].endswith("_tracking"):
            key = tuple(row[k] for k in ("group", "scenario", "controller", "replicate", "signal"))
            tracking.setdefault(key, []).append(row)
    for key, windows in tracking.items():
        if {r["phase"] for r in windows} != {"reference 1", "reference 2"} or len(windows) != 2:
            raise ValueError("Tracking summaries require exactly two reference windows")
        complete = all(r["status"] == "ok" for r in windows)
        summaries.append(dict(zip(("group", "scenario", "controller", "replicate", "signal"), key),
                              phase="tracking average", status="ok" if complete else "incomplete_windows",
                              **{metric: float(np.mean([r[metric] for r in windows])) if complete else np.nan
                                 for metric in ("rise_time", "nrmse")}))
    return summaries


def summarize_metrics(rows):
    """One observation per biological replicate; expose incomplete groups."""
    grouped = {}
    for row in rows:
        key = tuple(row[k] for k in ("scenario", "controller", "signal", "phase"))
        grouped.setdefault(key, []).append(row)
    result = []
    for key, members in sorted(grouped.items()):
        row = dict(zip(("scenario", "controller", "signal", "phase"), key))
        valid = [r for r in members if r["status"] == "ok"]
        row.update(n_total=len(members), n_valid=len(valid),
                   status="ok" if len(valid) == len(members) else "incomplete_replicates")
        for metric in ("rise_time", "nrmse"):
            mean = float(np.mean([r[metric] for r in valid])) if valid else np.nan
            row["mean_" + metric] = mean if len(valid) == len(members) else np.nan
            row["mean_" + metric + "_valid_only"] = mean
        result.append(row)
    return result


def plot_group(group, replicates, settings, end_minutes=None):
    """Draw the four common panels without duplicating controller-specific code."""
    import matplotlib.pyplot as plt

    if group.get("source") == "npy_od":
        figure, axes = plt.subplots(2, 1, sharex=True, figsize=settings["figsize"], layout="constrained")
        figure.suptitle(group["title"])
        for index, rep in enumerate(replicates):
            color = settings["colors"][index % len(settings["colors"])]
            axes[0].plot(rep.time, rep.od, color=color, alpha=0.6, label=rep.label)
            axes[1].step(rep.time, rep.pump1, where="post", color=color, alpha=0.6, label=rep.label)
        grid, mean = average_trajectory(replicates, "time", "od")
        axes[0].plot(grid, mean, color="black", linewidth=2.5, label="Average")
        axes[0].plot(replicates[0].time, replicates[0].od_target, "r--", label="Reference")
        for axis, label in zip(axes, ("OD", "Pump 1")):
            axis.set_ylabel(label)
            axis.set_xlim(0, max(rep.time[-1] for rep in replicates))
            axis.legend(loc="upper right", fontsize="small")
        axes[-1].set_xlabel("Time (min)")
        return figure

    figure, axes = plt.subplots(
        4, 1, sharex=True, figsize=settings["figsize"],
        gridspec_kw={"height_ratios": settings["height_ratios"]}, layout="constrained",
    )
    figure.suptitle(group["title"])
    for index, rep in enumerate(replicates):
        color = settings["colors"][index % len(settings["colors"])]
        style = dict(color=color, alpha=0.6, linewidth=1.5, label=rep.label)
        for axis, target in zip(axes[:2], (rep.ratio_target, rep.od_target)):
            axis.plot(rep.time, target, "r--", alpha=0.5,
                      label="Reference" if index == 0 else "_nolegend_")
        axes[0].plot(rep.ratio_time, rep.ratio,
                     marker=settings["markers"][index % len(settings["markers"])], **style)
        axes[1].plot(rep.time, rep.od, **style)
        for axis, values in zip(axes[2:], (rep.pump1, rep.pump3)):
            axis.step(rep.time, values, where="post", **style)
    for axis, (time_attr, value_attr) in zip(axes[:2], (("ratio_time", "ratio"), ("time", "od"))):
        grid, mean = average_trajectory(replicates, time_attr, value_attr)
        axis.plot(grid, mean, color="black", linewidth=2.5, label="Average")
    for axis, label, limits in zip(axes, ("Ratio", "OD", "Pump 1", "Pump 3"), settings["limits"]):
        axis.set_ylabel(label)
        axis.set_ylim(limits)
        axis.set_xlim(0, end_minutes if end_minutes is not None else
                      max(max(rep.time[-1], rep.ratio_time[-1]) for rep in replicates))
        axis.legend(loc="upper right", fontsize="small", ncol=4)
        for spine in axis.spines.values():
            spine.set_color("grey")
    axes[-1].set_xlabel("Time (min)")
    if end_minutes is not None:
        ticks = axes[-1].get_xticks()
        axes[-1].set_xticks(np.r_[ticks[(ticks >= 0) & (ticks < end_minutes)], end_minutes])
    return figure


def compare_controllers(rows, pairing=None):
    """Reproduce the baseline Welch two-sample tests.

    The baseline analysis treated replicate-level values as independent and
    used a two-sided Welch test (`equal_var=False`). `pairing` is accepted for
    configuration compatibility but is intentionally not used here.
    """
    pairing = pairing or {}
    result = []
    for scenario, signal, phase in sorted({(r["scenario"], r["signal"], r["phase"]) for r in rows}):
        selected = [r for r in rows if (r["scenario"], r["signal"], r["phase"]) == (scenario, signal, phase)]
        controllers = sorted({r["controller"] for r in selected})
        for first, second in combinations(controllers, 2):
            samples = {}
            for controller in (first, second):
                members = [r for r in selected if r["controller"] == controller]
                if len({r["replicate"] for r in members}) != len(members):
                    raise ValueError("Replicate labels must be unique within a scenario and controller")
                samples[controller] = {r["replicate"]: r for r in members}
            for metric in ("rise_time", "nrmse"):
                row = dict(scenario=scenario, signal=signal, phase=phase, metric=metric,
                           controller_1=first, controller_2=second, n_1=len(samples[first]),
                           n_2=len(samples[second]), n_pairs=0, t_statistic=np.nan, p_value=np.nan,
                           test="Welch two-tailed t-test", status="insufficient_samples")
                for number, controller in enumerate((first, second), 1):
                    values = [r[metric] for r in samples[controller].values()]
                    row[f"mean_{number}"] = float(np.mean(values))
                a = np.asarray([value[metric] for value in samples[first].values()
                                if np.isfinite(value[metric])], dtype=float)
                b = np.asarray([value[metric] for value in samples[second].values()
                                if np.isfinite(value[metric])], dtype=float)
                row["n_1"], row["n_2"] = len(a), len(b)
                if min(len(a), len(b)) >= 2:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        statistic, probability = ttest_ind(a, b, equal_var=False,
                                                           alternative="two-sided")
                    row.update(t_statistic=float(statistic), p_value=float(probability), status="ok")
                result.append(row)
    return result


def warn_shared_npy_trajectories(experiments):
    """Flag identical cross-controller OD records that may not be independent."""
    groups = [(group, reps) for group, reps in experiments if group.get("source") == "npy_od"]
    for (first, first_reps), (second, second_reps) in combinations(groups, 2):
        if first["scenario"] != second["scenario"] or first["controller"] == second["controller"]:
            continue
        for a in first_reps:
            for b in second_reps:
                n = min(len(a.time), len(b.time))
                if np.array_equal(a.time[:n], b.time[:n]) and np.array_equal(a.od[:n], b.od[:n]):
                    warnings.warn(
                        f'{first["id"]} {a.label} and {second["id"]} {b.label}: '
                        f'all {n} shared OD samples are identical; controller comparisons may not be independent',
                        stacklevel=2,
                    )


def write_csv(rows, destination, fieldnames=None):
    """Missing metrics are empty CSV cells, accompanied by explicit status fields."""
    with Path(destination).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames or list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if isinstance(value, (float, np.floating)) and not np.isfinite(value)
                             else value for key, value in row.items()})


def _paper_value(value, digits=2):
    """Format a metric for the manuscript-style console tables."""
    if value is None or not np.isfinite(value):
        return "-"
    return f"{value:.{digits}f}"


def _paper_table(title, headers, rows):
    """Print a compact, aligned table with the manuscript's column order."""
    widths = [len(str(header)) for header in headers]
    for row in rows:
        for index, value in enumerate(row):
            widths[index] = max(widths[index], len(str(value)))
    rule = "  ".join("-" * width for width in widths)
    print(f"\n{title}")
    print("  ".join(str(header).ljust(widths[index])
                    for index, header in enumerate(headers)))
    print(rule)
    for row in rows:
        print("  ".join(str(value).ljust(widths[index])
                        for index, value in enumerate(row)))


def print_paper_tables(summaries, comparisons):
    """Print Tables I-IV in the order and layout used by the manuscript."""
    lookup = {(row["scenario"], row["controller"], row["signal"], row["phase"]): row
              for row in summaries}
    test_lookup = {(row["scenario"], row["signal"], row["phase"], row["metric"]): row
                   for row in comparisons}

    reservoir = []
    for controller in ("PI", "MPC", "DQN"):
        row = lookup.get(("chi_bio_od_regulation", controller, "OD", "full"))
        if row:
            reservoir.append((controller, _paper_value(row["mean_rise_time"]),
                              _paper_value(row["mean_nrmse"], 3)))
    _paper_table("TABLE I  RESERVOIR CONTROL", ("Controller", "Rise time (min)", "NRMSE"), reservoir)

    temperature = []
    for controller in ("PI", "MPC", "DQN"):
        before = lookup.get(("temperature_before", controller, "OD", "full"))
        after = lookup.get(("temperature_after", controller, "OD", "full"))
        if before or after:
            temperature.append((controller,
                               _paper_value(before["mean_nrmse"], 3) if before else "-",
                               _paper_value(after["mean_nrmse"], 3) if after else "-"))
    _paper_table("TABLE II  NRMSE BEFORE AND AFTER TEMPERATURE CHANGE",
                 ("Controller", "37 C", "30 C"), temperature)

    mixing = []
    for scenario, label in (("ratio_regulation", "Regulation"),
                            ("ratio_tracking", "Ratio tracking"),
                            ("od_tracking", "OD tracking")):
        for signal in ("Ratio", "OD"):
            sc = lookup.get((scenario, "SC", signal, "full"))
            dqn = lookup.get((scenario, "DQN", signal, "full"))
            if scenario.endswith("tracking"):
                sc = lookup.get((scenario, "SC", signal, "tracking average"))
                dqn = lookup.get((scenario, "DQN", signal, "tracking average"))
            if not sc and not dqn:
                continue
            comparison_phase = "tracking average" if scenario.endswith("tracking") else "full"
            rt = test_lookup.get((scenario, signal, comparison_phase, "rise_time"))
            # Table III reports rise time only for the signal whose reference
            # changes in each tracking experiment; the other signal remains
            # a valid NRMSE measurement but has no new-setpoint rise event.
            if ((scenario == "ratio_tracking" and signal == "OD")
                    or (scenario == "od_tracking" and signal == "Ratio")):
                rt = None
            nr = test_lookup.get((scenario, signal, comparison_phase, "nrmse"))
            rise_reported = not ((scenario == "ratio_tracking" and signal == "OD")
                                 or (scenario == "od_tracking" and signal == "Ratio"))
            mixing.append((label, signal,
                           _paper_value(sc["mean_rise_time"]) if sc and rise_reported else "-",
                           _paper_value(dqn["mean_rise_time"]) if dqn and rise_reported else "-",
                           _paper_value(rt.get("p_value"), 2) if rt else "-",
                           _paper_value(sc["mean_nrmse"], 3) if sc else "-",
                           _paper_value(dqn["mean_nrmse"], 3) if dqn else "-",
                           _paper_value(nr.get("p_value"), 2) if nr else "-"))
    _paper_table("TABLE III  MIXING-CHAMBER PERFORMANCE",
                 ("Experiment", "Signal", "SC rise", "DQN rise", "p",
                  "SC NRMSE", "DQN NRMSE", "p"), mixing)

    robustness = []
    for signal in ("Ratio", "OD"):
        before_sc = lookup.get(("robustness", "SC", signal, "before"))
        before_dqn = lookup.get(("robustness", "DQN", signal, "before"))
        after_sc = lookup.get(("robustness", "SC", signal, "after"))
        after_dqn = lookup.get(("robustness", "DQN", signal, "after"))
        if before_sc or before_dqn or after_sc or after_dqn:
            before_test = test_lookup.get(("robustness", signal, "before", "nrmse"))
            after_test = test_lookup.get(("robustness", signal, "after", "nrmse"))
            robustness.append((signal,
                               _paper_value(before_sc["mean_nrmse"], 3) if before_sc else "-",
                               _paper_value(before_dqn["mean_nrmse"], 3) if before_dqn else "-",
                               _paper_value(before_test["p_value"], 2) if before_test else "-",
                               _paper_value(after_sc["mean_nrmse"], 3) if after_sc else "-",
                               _paper_value(after_dqn["mean_nrmse"], 3) if after_dqn else "-",
                               _paper_value(after_test["p_value"], 2) if after_test else "-"))
    _paper_table("TABLE IV  ROBUSTNESS TO DILUTION",
                 ("Signal", "Before SC", "Before DQN", "p", "After SC", "After DQN", "p"), robustness)

    print("\nNotes: NRMSE is the revised steady-state metric from the manuscript.")
    print("p-values use the baseline two-sided Welch test (unequal variance).")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-dir", type=Path, help="Override the configured data directory")
    parser.add_argument("--output-dir", type=Path, default=HERE / "composition_control_results")
    parser.add_argument("--group", action="append", help="Group ID to run; repeat to select several")
    parser.add_argument("--rise-band", "--settling-band", type=float, default=0.2,
                        help="Rise-time tolerance as a fraction of steady state (default 0.2)")
    parser.add_argument("--list-groups", action="store_true", help="List available groups and exit")
    parser.add_argument("--no-show", action="store_true", help="Save plots without opening windows")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        if args.list_groups:
            for group in config["groups"]:
                print(f'{group["id"]}: {group["title"]}')
            return 0
        if args.data_dir:
            config["data_dir"] = args.data_dir.resolve()
        selected = set(args.group or [g["id"] for g in config["groups"]])
        unknown = selected - {g["id"] for g in config["groups"]}
        if unknown:
            raise ValueError(f"Unknown group IDs: {', '.join(sorted(unknown))}")
        experiments = [(g, [load_replicate(r, g, config) for r in g["replicates"]])
                       for g in config["groups"] if g["id"] in selected]
        warn_shared_npy_trajectories(experiments)
        if not np.isfinite(args.rise_band) or args.rise_band <= 0:
            raise ValueError("Rise-time tolerance must be finite and positive")
        diagnostics = [row for group, reps in experiments for row in diagnostic_metric_rows(group, reps)]
        metrics = [row for group, reps in experiments for row in metric_rows(group, reps, args.rise_band)]
        replicate_rows = replicate_summaries(metrics)
        summaries = summarize_metrics(replicate_rows)
        comparisons = compare_controllers(replicate_rows, config.get("paired_replicates"))
        averages = []
        for group, reps in experiments:
            signals = [("OD", "time", "od")]
            if group.get("source") != "npy_od":
                signals.insert(0, ("Ratio", "ratio_time", "ratio"))
            for signal, time_attr, value_attr in signals:
                grid, mean = average_trajectory(reps, time_attr, value_attr)
                averages += [dict(group=group["id"], signal=signal, time=float(t), average=float(v))
                             for t, v in zip(grid, mean)]
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))

    import matplotlib
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(metrics, args.output_dir / "metrics.csv")
    write_csv(diagnostics, args.output_dir / "diagnostic_errors.csv")
    write_csv(replicate_rows, args.output_dir / "replicate_summaries.csv")
    write_csv(summaries, args.output_dir / "summary.csv")
    write_csv(averages, args.output_dir / "average_trajectories.csv")
    comparison_fields = ["scenario", "signal", "phase", "metric", "controller_1", "controller_2",
                         "n_1", "n_2", "n_pairs", "t_statistic", "p_value", "test", "status", "mean_1", "mean_2"]
    write_csv(comparisons, args.output_dir / "controller_comparisons.csv", comparison_fields)
    write_csv([{key: r[key] for key in ("group", "scenario", "controller", "replicate", "signal", "phase",
                                       "window_start", "rise_time", "steady_state", "reference", "status")}
               for r in metrics], args.output_dir / "rise_times.csv")
    for group, reps in experiments:
        figure = plot_group(group, reps, config["plot"], group.get("max_time_minutes", config["max_time_minutes"]))
        filename = "".join(c if c.isalnum() or c in "_-" else "_" for c in group["id"])
        figure.savefig(args.output_dir / f"{filename}.png", dpi=150)
        if args.no_show:
            plt.close(figure)
    print_paper_tables(summaries, comparisons)
    print(f"\nResults saved to {args.output_dir.resolve()}")
    if not args.no_show:
        plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
