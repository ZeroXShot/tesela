"""Markdown tables from the benchmark CSVs, for docs/evaluation.md and the README.

Usage: python -I bench/report.py <loader.csv> <write.csv> <read-warm.csv> [<read-cold.csv>]
       python -I bench/report.py --summary <loader.csv> <write.csv>      (the README's table)

Tables are printed in the order given; a file named "-" is skipped. Values are copied from the CSVs, rounded for
reading; nothing is computed here but ratios of numbers in the same row.
"""
import csv
import sys

SHORT = {"Dataset002_Heart": "Heart", "Dataset004_Hippocampus": "Hippocampus", "Dataset005_Prostate": "Prostate",
         "Dataset009_Spleen": "Spleen"}


def mib(x):
    x = float(x)
    return f"{x:.1f}" if x < 10 else f"{x:.0f}"


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def name(r):
    return f"{SHORT.get(r['dataset'], r['dataset'])} {r['config']}"


def loader(path):
    print("| Configuration | Batch | python-blosc2 | Tesela | Speed-up (95 % CI) |")
    print("|---|---:|---:|---:|---|")
    for r in rows(path):
        print(f"| {name(r)} | {r['batch_size']} | {float(r['blosc2_ms_per_batch']):.1f} ms | "
              f"{float(r['tesela_ms_per_batch']):.1f} ms | **×{float(r['speedup']):.2f}** "
              f"[{float(r['ci_low']):.2f}, {float(r['ci_high']):.2f}] |")


def write(path):
    rs = rows(path)
    memory = "blosc2_peak_added_mib" in rs[0]
    head = "| Configuration | Cases (MiB in) | python-blosc2 | Tesela | Speed-up | Same blocks |"
    rule = "|---|---:|---:|---:|---|---|"
    if memory:
        head += " Peak added, largest case: python-blosc2 / Tesela |"
        rule += "---|"
    print(head)
    print(rule)
    for r in rs:
        line = (f"| {name(r)} | {r['cases']} ({mib(r['input_mib'])}) | {float(r['blosc2_s']):.2f} s | "
                f"{float(r['tesela_s']):.2f} s | **×{float(r['speedup']):.2f}** | {r['same_blocks']} |")
        if memory:
            line += (f" {mib(r['blosc2_peak_added_mib'])} / {mib(r['tesela_peak_added_mib'])} MiB "
                     f"({mib(r['memory_case_input_mib'])} MiB in) |")
        print(line)


def read(path):
    print("| Configuration | MiB per file | Open: python-blosc2 / Tesela / Tesela mmap | "
          "Read, 1 thread | Read, 4 threads |")
    print("|---|---:|---|---|---|")
    for r in rows(path):
        per_file = float(r["mib"]) / int(r["files"])

        def trio(kind):
            b, t, m = (float(r[f"{kind}_{be}_ms"]) for be in ("blosc2", "tesela", "tesela-mmap"))
            return f"{b:.2f} / {t:.2f} / {m:.2f} ms"

        def trio_x(t):
            b, te, m = (float(r[f"read_{be}_x{t}_ms"]) for be in ("blosc2", "tesela", "tesela-mmap"))
            return f"{b:.2f} / {te:.2f} / {m:.2f} ms"

        print(f"| {name(r)} | {per_file:.1f} | {trio('open')} | {trio_x(1)} | {trio_x(4)} |")


def summary(loader_path, write_path):
    """One row per configuration: the data loader and save_case side by side."""
    saves = {name(r): r for r in rows(write_path)}
    print("| Configuration | Data loader, per batch | Speed-up (95 % CI) | `save_case` speed-up | "
          "`save_case` peak memory |")
    print("|---|---:|---|---:|---:|")
    for r in rows(loader_path):
        w = saves[name(r)]
        print(f"| {name(r)} | {float(r['blosc2_ms_per_batch']):.1f} → {float(r['tesela_ms_per_batch']):.1f} ms | "
              f"**×{float(r['speedup']):.2f}** [{float(r['ci_low']):.2f}, {float(r['ci_high']):.2f}] | "
              f"**×{float(w['speedup']):.2f}** | "
              f"{mib(w['blosc2_peak_added_mib'])} → {mib(w['tesela_peak_added_mib'])} MiB |")


def main():
    if sys.argv[1:2] == ["--summary"]:
        if len(sys.argv) != 4:
            raise SystemExit(__doc__)
        summary(sys.argv[2], sys.argv[3])
        return
    paths = sys.argv[1:]
    if len(paths) < 3:
        raise SystemExit(__doc__)
    for title, fn, path in zip(("Data loader", "save_case", "Reads, warm", "Reads, cold"),
                               (loader, write, read, read), paths):
        if path == "-":
            continue
        print(f"\n### {title}\n")
        fn(path)


if __name__ == "__main__":
    main()
