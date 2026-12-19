"""Recompute the published K1 results from the bundled, anonymized aggregates."""

import json
from pathlib import Path


def summarize(runs, engine):
    selected = [run for run in runs if run["engine"] == engine]
    frames = sum(run["frames"] for run in selected)
    duration = sum(run["total_s"] for run in selected)
    forward = sum(run["forward_s"] for run in selected)
    cpu = sum(run["process_cpu_s"] for run in selected)
    rss = max(run["max_sampled_rss_mib"] for run in selected)
    fps = frames / duration
    print(f"{engine:8}  {frames} frames in {duration:.2f} s   {fps:.2f} fps")
    print(
        f"          {1000 / fps:.1f} ms/frame   forward {1000 * forward / frames:.1f} ms/frame"
    )
    print(f"          process CPU {100 * cpu / duration:.1f}%   sampled RSS max {rss:.1f} MiB")
    return fps


def main():
    data = json.loads(Path(__file__).with_name("measurements.json").read_text(encoding="utf-8"))
    print(data["date"], data["board"])
    runs = data["fixed_input"]["runs_in_order"]
    print("\nFixed input | preprocessing + forward pass + postprocessing")
    official = summarize(runs, "official")
    kestrel = summarize(runs, "kestrel")
    print(f"Kestrel throughput: {kestrel / official:.2f}x")
    print(f"Mean time per frame reduced by {1 - official / kestrel:.1%}")
    print("\nTimestamped replay | latest available frame")
    for engine, run in data["replay"]["runs"].items():
        print(f"{engine:8}  {run['completed']} completed by {run['last_completed_s']:.2f} s")
    print("\nIndicator review | one HTTP request per runtime")
    review = data["light_review"]
    print(
        "Red cluster sizes (px):", [check["red_cluster_pixels"] for check in review["checks"]]
    )
    for engine, run in review["runs"].items():
        print(f"{engine:8}  content={run['message']['content']!r}   {run['http_s']:.2f} s")


if __name__ == "__main__":
    main()
