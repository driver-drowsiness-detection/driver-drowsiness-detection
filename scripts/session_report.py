"""Make a standalone, offline comparison from a completed MARVEL log."""
import argparse
from html import escape
import json
from pathlib import Path
from statistics import median

from evaluate_events import score
from profile_runtime import summarize
from timeline import render, MODES


def number(value, unit="", digits=2):
    return "Unavailable" if value is None else f"{value:,.{digits}f}{unit}"


def table(headers, rows):
    head = "".join(f"<th>{escape(item)}</th>" for item in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in row)
                   + "</tr>" for row in rows)
    return f"<div class=scroll><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def page(log, data, evaluation):
    demo = data["source_kind"] == "scripted_estimates"
    modes = [m for m in MODES if m in data["valid_observations_by_mode"]]
    if not modes or data["alert_mode"] not in modes:
        raise ValueError("A completed monitor comparison is required")
    total = data["observations"]
    title = "Offline system check" if demo else "Eye closure comparison"
    if demo:
        note = ("Scripted scores exercise three real timers. The model checks use a separate "
                "blank image and a numeric input. This run measures no participant.")
    elif data["synthetic"]:
        note = "Scripted or repeated material. Use these results to check software behavior only."
    else:
        note = "Stationary research session. An alert records a timer transition. It cannot establish fatigue."
    if data["media_exhausted"] is False:
        note += " Replay stopped early. Results cover a partial clip."
    cards = [("Scripted samples" if demo else "Frames", f"{data['frames']:,}"),
             ("Sample span", number(data["sample_span_s"], " s")),
             ("Alert source", data["alert_mode"].upper())]
    age = data["estimated_read_completion_to_decision_s"]
    processing = data["perception_through_decision_ms"]
    if age:
        cards.append(("Read to decision · p95", number(age["p95"] * 1000, " ms")))
    elif processing:
        cards.append(("Processing · p95", number(processing["p95"], " ms")))
    elif demo:
        cards.append(("Model probes", "Passed"))
    tiles = "".join(f"<div><span>{key}</span><strong>{value}</strong></div>" for key, value in cards)
    rows = []
    for m in modes:
        known = data["valid_observations_by_mode"][m]
        events = [data["events"].get(m + ":" + k, 0)
                  for k in ("PROLONGED_CLOSURE", "RECOVERED", "MONITORING_UNAVAILABLE", "TRACK_ENDED_UNRESOLVED")]
        outstanding = (data["active_episodes"] or {}).get(m)
        rows.append([m.upper(), f"{known:,} / {total:,}", f"{known/total:.1%}", *events,
                     "Active" if outstanding else "Clear"])
    results = table(["Mode", "Known samples", "Share", "Alerts", "Recovered", "Unavailable",
                     "Lost track in alarm", "At end"], rows)
    heading = "Three methods on the same clock" if len(modes) == 3 else "Recorded observations"
    audio = data["audio_calls"]
    sound = "Sound disabled."
    if data["audio_enabled"]:
        sound = (f"Tone requests {audio.get('sound_requested', 0)}. Completed calls "
                 f"{audio.get('playback_call_completed', 0)}. Failures {audio.get('playback_failed', 0)}. "
                 f"Busy drops {audio.get('busy_dropped', 0)}. Audibility requires a listener.")
    if total > 1:
        chart = render(log)
    else:
        chart = "<p>A time plot requires at least two samples.</p>"

    extra_sections = []
    tiers_by_mode = data.get("tiers_by_mode")
    if tiers_by_mode:
        tier_names = (
            "LOW_CLOSURE_BURDEN",
            "ELEVATED_CLOSURE_BURDEN",
            "HIGH_CLOSURE_BURDEN",
            "PROLONGED_CLOSURE",
            "INSUFFICIENT_WINDOW",
            "UNKNOWN",
        )
        tier_rows = [
            [m.upper(), *(tiers_by_mode.get(m, {}).get(t, 0) for t in tier_names)]
            for m in modes
        ]
        extra_sections.append(
            "<h2>Operational closure-burden tiers</h2>"
            "<p>Experimental rolling-window proxy tiers (not clinical fatigue diagnoses). "
            f"Supporting prolonged mouth openings observed: {data.get('prolonged_mouth_openings', 0)}.</p>"
            + table(
                ["Mode", "Low", "Elevated", "High", "Prolonged Alert", "Warming Up", "Unknown"],
                tier_rows,
            )
        )

    voice = data.get("voice_summary")
    if voice:
        gen = voice.get("generation_s")
        statuses = voice.get("statuses", {})
        sources = voice.get("sources", {})
        summary_line = (
            f"Voice mode: {data.get('voice_mode') or 'enabled'} "
            f"({data.get('voice_backend') or 'fixed'}). "
            f"Generated {statuses.get('generated', 0)} "
            f"(LLM: {sources.get('local_llm', 0) + sources.get('local_chat', 0)}, "
            f"mock: {sources.get('mock', 0)}, "
            f"fallback: {sources.get('fixed_fallback', 0)}). "
            f"Playback requests: {statuses.get('playback_requested', 0)}. "
            f"Median generation: {number(gen['median'], ' s') if gen else 'Unavailable'}."
        )
        warning_rows = [
            [
                w.get("event_id") or "",
                w.get("scenario") or "",
                w.get("source") or "",
                number(w.get("generation_s"), " s"),
                w.get("text") or "",
            ]
            for w in voice.get("warnings", [])
        ]
        voice_table = (
            table(["Event", "Scenario", "Source", "Latency", "Spoken warning"], warning_rows)
            if warning_rows
            else "<p>No voice warnings were generated during this session.</p>"
        )
        extra_sections.append(
            f"<h2>Reasoning &amp; voice actuation</h2><p>{escape(summary_line)}</p>{voice_table}"
        )

    detail = "<p>No interval labels were supplied. Event recall and false alert rates are unavailable.</p>"
    if evaluation:
        provenance = "Scripted intervals" if evaluation["synthetic"] else "Provided intervals"
        if evaluation.get("split") in ("calibration", "validation", "test"):
            provenance += " · " + evaluation["split"]
        scored = []
        for name in modes:
            r = evaluation["modes"][name]
            scored.append([name.upper(), f"{r['detected']} / {r['truth_events']}", r["missed"],
                           r["duplicates"], r["false_alerts"], number(r["observed_negative_seconds"], " s"),
                           number(r["false_per_observed_negative_hour"]), f"{r['observation_coverage']:.1%}",
                           number(median(r["onset_to_alert_s"]) if r["onset_to_alert_s"] else None, " s")])
        detail = f"<p>{provenance}. Read hourly rates alongside the observed negative time.</p>" + table(
            ["Mode", "Detected", "Missed", "Duplicates", "False", "Negative time", "False / hour",
             "Time covered", "Median delay"], scored)
    if demo:
        detail = ("<p>The short blink and a one eye disagreement must cause no alert. "
                  "Sustained bilateral closure must cause one alert per mode, followed by one recovery. "
                  "Missing observations must produce a separate unavailable event.</p>")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>MARVEL | {title}</title>
<style>
*{{box-sizing:border-box}} body{{background:#f3f6f7;color:#163047;font:16px/1.55 "Segoe UI",sans-serif;margin:0}}
main{{margin:0 auto;padding:28px 20px 48px;max-width:1160px}}
header{{background:#112c3e;color:#f7ffff;padding:27px 32px;border-radius:18px}}
small{{font-weight:600;letter-spacing:2px;color:#82dbcb}}
h1{{margin:8px 0;font-size:clamp(26px,4vw,39px);line-height:1.2}} h2{{font-size:21px;margin:26px 0 10px}}
header p{{margin:8px 0;color:#cfdee8;max-width:80ch}}
section{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:16px;margin-top:22px}}
span,strong{{display:block}}span{{font-size:14px;color:#bdd5e2}}strong{{font-size:25px}}
.scroll{{overflow:auto;border-radius:12px;background:white}}table{{border-collapse:collapse;width:100%;white-space:nowrap}}
th,td{{padding:11px 15px;text-align:right;border-bottom:1px solid #e0e9eb;font-variant-numeric:tabular-nums}}
th{{background:#def0ed;color:#175749;font-size:14px}}td:first-child,th:first-child{{text-align:left;font-weight:600}}
svg{{width:100%;height:auto;min-width:790px;display:block}}footer{{font-size:14px;color:#475f71;margin-top:22px}}
@media print{{body{{background:white}}header,header p,small,span{{color:#163047}}.scroll{{overflow:visible}}td,th{{padding:5px;font-size:10px}}svg{{min-width:0}}}}
</style></head><body><main><header><small>MARVEL &nbsp; / &nbsp; {escape(data['bundle_id'] or 'custom')}</small>
<h1>{title}</h1><p>{note}</p><section>{tiles}</section></header>
<h2>{heading}</h2>{results}
<p>Known means both eyes agreed. The denominator includes {data['heartbeats']} camera stall updates.
A timer can stay active while the current observation is unknown. {escape(sound)}</p>
<div class=scroll>{chart}</div>{"".join(extra_sections)}<h2>{"Expected behavior" if demo else "Event evaluation"}</h2>{detail}
<footer>Local research prototype &nbsp; / &nbsp; No images or source paths in this page.
Processing time excludes camera exposure and sound playback.</footer></main></body></html>"""


def report(log, labels=None, *, checks=None):
    output = log.with_suffix(".html")
    summary = log.with_suffix(".summary.json")
    if output.exists() or summary.exists():
        raise FileExistsError("Session report already exists. Preserve the earlier result")
    data = summarize(log)
    data.pop("source")
    if data["source_kind"] == "scripted_estimates" and not checks:
        raise ValueError("Run the offline system check to verify the model probes")
    evaluation = score(log, json.loads(labels.read_text(encoding="utf-8"))) if labels else None
    html = page(log, data, evaluation)
    with summary.open("x", encoding="utf-8") as handle:
        json.dump(dict(runtime=data, evaluation=evaluation, checks=checks), handle, indent=2, allow_nan=False)
    with output.open("x", encoding="utf-8") as handle:
        handle.write(html)
    print(f"Report saved to {output}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--labels", type=Path)
    args = parser.parse_args()
    report(args.log, args.labels)
