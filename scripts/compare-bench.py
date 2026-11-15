#!/usr/bin/env python3
"""Compare private model_bench JSONL files without printing transcripts.

Two files default to baseline/candidate; four use A/B/B/A. For arbitrary runs:
  compare-bench.py baseline=a.jsonl candidate=b.jsonl candidate=c.jsonl baseline=d.jsonl
Exit 1 means differing outputs/settings/coverage; exit 2 means invalid input.
"""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import statistics
import sys
import unicodedata


def words(text):
    return re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())


def edit_count(reference, candidate):
    """Word-level Levenshtein distance, with O(candidate words) memory."""
    row = list(range(len(candidate) + 1))
    for i, expected in enumerate(reference, 1):
        next_row = [i]
        for j, actual in enumerate(candidate, 1):
            next_row.append(min(next_row[-1] + 1, row[j] + 1,
                                row[j - 1] + (expected != actual)))
        row = next_row
    return row[-1]


def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * fraction) - 1)]


def read_run(path):
    with path.open() as source:
        events = []
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from None
            if not isinstance(event, dict):
                raise ValueError(f"{path}:{line_number}: expected an object")
            events.append(event)
    if not events or events[0].get("event") != "load" or events[-1].get("event") != "unload":
        raise ValueError(f"{path}: incomplete run, expected load ... unload")
    if sum(e.get("event") == "load" for e in events) != 1:
        raise ValueError(f"{path}: expected one model load per file")
    if any(e.get("event") not in {"load", "run", "unload"} for e in events):
        raise ValueError(f"{path}: error or unknown event in run")
    load = events[0]
    rows = [e for e in events if e.get("event") == "run"]
    if not rows:
        raise ValueError(f"{path}: no recordings")
    indexed = {}
    repetitions = defaultdict(list)
    for row in rows:
        if not {"file", "text", "language", "segments", "elapsed_ms"} <= row.keys():
            raise ValueError(f"{path}: recording lacks required fields")
        elapsed = row["elapsed_ms"]
        if not isinstance(elapsed, (int, float)) or not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError(f"{path}: invalid elapsed_ms")
        key = (row.get("repetition", 0), row["file"])
        if key in indexed:
            raise ValueError(f"{path}: duplicate recording in repetition {key[0]}")
        indexed[key] = row
        repetitions[key[0]].append(row)
    if "recordings" in load and (
        len(repetitions) != load["repeats"]
        or set(repetitions) != set(range(load["repeats"]))
        or any(len(group) != load["recordings"] for group in repetitions.values())
    ):
        raise ValueError(f"{path}: recording count does not match load metadata")
    # Each repetition is a run. Exclude its first clip only for timing, never
    # for correctness or memory. A one-clip run has no warmed latency estimate.
    warmed = [[r["elapsed_ms"] for r in group[1:]] for group in repetitions.values()]
    medians = [statistics.median(group) for group in warmed if group]
    p90s = [percentile(group, 0.90) for group in warmed if group]
    footprints = [
        memory["physical_footprint_bytes"]
        for event in events
        for memory in [event.get("memory"), event.get("memory_after_session")]
        if memory and "physical_footprint_bytes" in memory
    ]
    return {"path": path, "load": load, "indexed": indexed, "rows": rows,
            "medians": medians, "p90s": p90s, "peak": max(footprints, default=None)}


def number(value):
    return "n/a" if value is None else f"{value:.2f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", help="JSONL path, optionally LABEL=PATH")
    parser.add_argument("--show", action="store_true", help="print differing transcripts and segments")
    args = parser.parse_args()
    if len(args.files) < 2:
        parser.error("provide at least two runs")
    defaults = ("baseline", "candidate", "candidate", "baseline") if len(args.files) > 2 else ("baseline", "candidate")
    runs = []
    for i, argument in enumerate(args.files):
        label, separator, filename = argument.partition("=")
        if not separator:
            filename, label = argument, defaults[i % len(defaults)]
        if not label:
            raise ValueError("build label must not be empty")
        run = read_run(Path(filename))
        run["label"] = label
        runs.append(run)

    reference = runs[0]
    failed = False
    print("Output agreement (exact text, language, segments, plus raw text/timestamp kind when present):")
    for run in runs[1:]:
        missing = reference["indexed"].keys() - run["indexed"].keys()
        extra = run["indexed"].keys() - reference["indexed"].keys()
        if missing or extra:
            failed = True
            print(f"  {run['path']}: coverage differs, missing={len(missing)}, extra={len(extra)}")
            for kind, keys in (("missing", missing), ("extra", extra)):
                for repetition, path in sorted(keys):
                    print(f"    {kind}: repeat={repetition} {path}")
        config_keys = ("arch", "backend", "options")
        settings_differ = [key for key in config_keys if reference["load"].get(key) != run["load"].get(key)]
        if Path(reference["load"].get("model", "")).name != Path(run["load"].get("model", "")).name:
            settings_differ.append("model filename")
        if settings_differ:
            failed = True
            print(f"  {run['path']}: settings differ: {', '.join(settings_differ)}")
        differing = 0
        errors = total_words = 0
        for key, expected in reference["indexed"].items():
            actual = run["indexed"].get(key)
            if actual is None:
                continue
            fields = [field for field in ("text", "language", "segments", "raw_text", "timestamp_kind")
                      if expected.get(field) != actual.get(field)]
            if not fields:
                continue
            differing += 1
            expected_words, actual_words = words(expected["text"]), words(actual["text"])
            edits = edit_count(expected_words, actual_words)
            errors += edits
            total_words += len(expected_words)
            print(f"  {run['path']}: repeat={key[0]} {key[1]} fields={','.join(fields)} "
                  f"normalized_word_edits={edits}/{len(expected_words)}")
            if args.show:
                print("    reference: " + json.dumps({f: expected.get(f) for f in fields}, ensure_ascii=False))
                print("    candidate: " + json.dumps({f: actual.get(f) for f in fields}, ensure_ascii=False))
        failed |= differing > 0
        compared = len(reference["indexed"].keys() & run["indexed"].keys())
        print(f"  {run['path']}: {compared - differing}/{compared} identical; "
              f"normalized word edits on differing clips={errors}/{total_words}")

    print("\nTiming, ms (first clip of each repetition excluded; p90 uses nearest rank):")
    print("build\tfile\trun medians\trun p90s\tload\tpeak footprint MiB (snapshots)")
    builds = defaultdict(list)
    for run in runs:
        builds[run["label"]].append(run)
        peak = None if run["peak"] is None else run["peak"] / 2**20
        print(f"{run['label']}\t{run['path']}\t{','.join(map(number, run['medians'])) or 'n/a'}\t"
              f"{','.join(map(number, run['p90s'])) or 'n/a'}\t{number(run['load'].get('load_ms'))}\t{number(peak)}")
    baseline_median = None
    print("\nBuild\truns\tmedian of run medians, ms\tchange vs first build\tpeak footprint MiB (snapshots)")
    for label, group in builds.items():
        medians = [value for run in group for value in run["medians"]]
        median = statistics.median(medians) if medians else None
        if label == reference["label"]:
            baseline_median = median
        change = ((median / baseline_median - 1) * 100
                  if median is not None and baseline_median else None)
        peaks = [run["peak"] / 2**20 for run in group if run["peak"] is not None]
        print(f"{label}\t{len(medians)}\t{number(median)}\t{number(change)}%\t{number(max(peaks) if peaks else None)}")
    return int(failed)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(2)
