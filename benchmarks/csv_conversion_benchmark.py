#!/usr/bin/env python3

import argparse
import csv
import io
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data_log import DataLog
from motec_log import MotecLog


def build_csv(rows, cols):
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["time"] + ["ch%d (V)" % i for i in range(cols)])

    for row in range(rows):
        t = row * 0.001
        writer.writerow(
            ["%.3f" % t] +
            ["%.6f" % math.sin((row + col) * 0.01) for col in range(cols)]
        )

    buffer.seek(0)
    return buffer


def main():
    parser = argparse.ArgumentParser(
        description="Non-gating benchmark for CSV to MoTeC conversion hot paths."
    )
    parser.add_argument("--rows", type=int, default=70000)
    parser.add_argument("--cols", type=int, default=100)
    parser.add_argument("--frequency", type=float, default=20.0)
    args = parser.parse_args()

    timings = {}

    start = time.perf_counter()
    csv_buffer = build_csv(args.rows, args.cols)
    timings["generate"] = time.perf_counter() - start

    data_log = DataLog()
    start = time.perf_counter()
    data_log.from_csv_log(csv_buffer)
    timings["parse"] = time.perf_counter() - start

    start = time.perf_counter()
    data_log.resample(args.frequency)
    timings["resample"] = time.perf_counter() - start

    motec_log = MotecLog()
    motec_log.initialize()
    start = time.perf_counter()
    motec_log.add_all_channels(data_log)
    timings["motec_build"] = time.perf_counter() - start

    start = time.perf_counter()
    motec_log.write(os.devnull)
    timings["write_to_null"] = time.perf_counter() - start

    total = sum(timings.values())
    print("rows=%d cols=%d frequency=%.3f" % (args.rows, args.cols, args.frequency))
    for name, seconds in timings.items():
        print("%-14s %.3fs" % (name, seconds))
    print("%-14s %.3fs" % ("total", total))


if __name__ == "__main__":
    main()
