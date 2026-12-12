"""Draw an offline SVG from recorded decisions. No images or paths are embedded."""
import argparse
from html import escape
import json
from pathlib import Path

COLORS = {"OPEN": "#23827c", "CLOSED": "#ef9450", "UNKNOWN": "#b7c3cd"}
MODES = ("ear", "cnn", "fusion")


def render(path):
    series = {mode: [] for mode in MODES}
    with path.open(encoding="utf-8") as stream:
        header = json.loads(next(stream))
        end = None
        for line in stream:
            row = json.loads(line)
            if row["run_id"] != header["run_id"] or end:
                raise ValueError("Mixed logs")
            if row["type"] == "run_end":
                end = row
            if row["type"] != "observation":
                continue
            for name, mode in row["modes"].items():
                decision = mode["decision"]
                alert = any(e["kind"] == "PROLONGED_CLOSURE" for e in decision["events"])
                series[name].append((row["t"], decision["observation"], alert))
    if not end or len(series["ear"]) < 2:
        raise ValueError("A completed run with at least two observations is required")
    start, stop = series["ear"][0][0], series["ear"][-1][0]
    span = stop - start
    gap = header["experimental_policy"]["max_gap_s"]
    modes = [name for name in MODES if series[name]]
    focus = next((t for t, _, alert in series[header["alert_mode"]] if alert), None)
    zoom = focus is not None and span > 10
    height = 220 + (len(modes) * 51 + 83) * (2 if zoom else 1)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 {height}" width="1100" height="{height}">',
           '<rect width="100%" height="100%" fill="#f7f9fa"/>',
           '<g font-family="Segoe UI,Arial,sans-serif" fill="#163047">']

    def label(x, y, value, size=15, weight=400):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}">{escape(value)}</text>')

    label(36, 41, "MARVEL    /    Eye observations", 27, 700)
    source = "Scripted or repeated media" if header["synthetic"] else "Recorded decisions"
    label(36, 69, f"{source}    |    {end['frames']:,} frames    |    {span:.2f} seconds    |    "
          f"Alert source {header['alert_mode'].upper()}")
    for index, (state, color) in enumerate(list(COLORS.items()) + [("ALERT", "#9f3147")]):
        x = 36 + 151 * index
        svg.append(f'<rect x="{x}" y="92" width="18" height="14" fill="{color}"/>')
        label(x + 26, 105, state.title())
    label(710, 105, "Blank space indicates a sampling gap", 14)

    def panel(top, a, b, title):
        label(36, top, title, 18, 600)
        def pos(t):
            return 132 + 785 * (t - a) / (b - a)
        for i, name in enumerate(modes):
            y = top + 22 + 51 * i
            label(36, y + 21, name.upper(), 15, 600)
            rows = series[name]
            selected = [r for r in rows if a <= r[0] <= b]
            if selected:
                known = sum(state != "UNKNOWN" for _, state, _ in selected)
                label(937, y + 21, f"{known/len(selected):.1%} known", 14)
            segments = []
            for (t, state, _), (u, _, _) in zip(rows, rows[1:]):
                if u <= a or t >= b or u - t > gap:
                    continue
                if segments and segments[-1][1:] == (t, state):
                    segments[-1] = (segments[-1][0], u, state)
                else:
                    segments.append((t, u, state))
            for t, u, state in segments:
                left, right = pos(max(t, a)), pos(min(u, b))
                svg.append(f'<rect x="{left:.2f}" y="{y}" width="{right-left:.2f}" height="30" '
                           f'fill="{COLORS[state]}"><title>{state} {t-start:.3f} to {u-start:.3f} s</title></rect>')
            for t, _, alert in selected:
                if alert:
                    x = pos(t)
                    svg.append(f'<path d="M{x:.2f} {y-5}v40" stroke="#9f3147" stroke-width="4">'
                               f'<title>Alert at {t-start:.3f} s</title></path>')
        for i in range(6):
            t = a + i * (b - a) / 5
            label(round(pos(t)) - 14, top + 51 * len(modes) + 27, f"{t-start:.1f}s", 13)

    panel(147, start, stop, "Whole run")
    if zoom:
        panel(230 + 51 * len(modes), max(start, focus - 4), min(stop, focus + 4),
              f"First selected alert at {focus-start:.3f} seconds")
    label(36, height - 25, "Known is the share of samples with a bilateral decision. The chart contains predictions only.", 14)
    return "\n".join(svg + ["</g></svg>"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    content = render(args.log)
    with args.output.open("x", encoding="utf-8") as output:
        output.write(content)
