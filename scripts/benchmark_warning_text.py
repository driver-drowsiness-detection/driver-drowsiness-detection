"""Benchmark local LLM warning generation across realistic telemetry scenarios."""
import argparse
import json
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from marvel.reasoning.local_model import create_generator


SCENARIOS = (
    dict(
        name="first_closure_1_5s",
        kind="PROLONGED_CLOSURE",
        event_id="bench:0",
        episode_id="ep:0",
        closure_s=1.5,
        episode_count=1,
        mode="ear",
        tier="PROLONGED_CLOSURE",
    ),
    dict(
        name="extended_closure_3_0s",
        kind="PROLONGED_CLOSURE",
        event_id="bench:1",
        episode_id="ep:1",
        closure_s=3.0,
        episode_count=1,
        mode="fusion",
        tier="HIGH_CLOSURE_BURDEN",
        closure_fraction=0.42,
    ),
    dict(
        name="repeated_closure_2nd",
        kind="PROLONGED_CLOSURE",
        event_id="bench:2",
        episode_id="ep:2",
        closure_s=1.8,
        episode_count=2,
        mode="fusion",
        tier="PROLONGED_CLOSURE",
        closure_fraction=0.28,
    ),
    dict(
        name="repeated_closure_3rd_severe",
        kind="PROLONGED_CLOSURE",
        event_id="bench:3",
        episode_id="ep:3",
        closure_s=4.0,
        episode_count=3,
        mode="cnn",
        tier="PROLONGED_CLOSURE",
        closure_fraction=0.55,
    ),
    dict(
        name="closure_with_mouth_opening",
        kind="PROLONGED_CLOSURE",
        event_id="bench:4",
        episode_id="ep:4",
        closure_s=2.0,
        episode_count=1,
        mode="ear",
        yawn_count=2,
        mar=0.72,
    ),
    dict(
        name="monitoring_unavailable",
        kind="MONITORING_UNAVAILABLE",
        event_id="bench:5",
        episode_id=None,
        closure_s=0.0,
        mode="ear",
    ),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/llm/SmolLM2-360M-Instruct"),
    )
    parser.add_argument(
        "--backend",
        choices=("local_hf", "local_chat", "mock"),
        default="local_hf",
    )
    parser.add_argument("--endpoint")
    parser.add_argument("--model-name")
    parser.add_argument("--strict-allowlist", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("Choose a new report path")

    started = time.perf_counter()
    generator = create_generator(
        args.backend,
        folder=args.model,
        endpoint=args.endpoint,
        model_name=args.model_name,
        allow_validated_freeform=not args.strict_allowlist,
    )
    load_s = time.perf_counter() - started
    cases = []
    for scenario in SCENARIOS:
        event = {k: v for k, v in scenario.items() if k != "name"}
        result = generator.generate(event)
        cases.append(dict(case=scenario["name"], **result))

    latencies = [c["generation_s"] for c in cases]
    accepted = sum(c["source"] in ("local_llm", "local_chat", "mock") for c in cases)
    report = {
        "synthetic": True,
        "backend": args.backend,
        "strict_allowlist": args.strict_allowlist,
        "load_s": load_s,
        "total_cases": len(cases),
        "accepted_cases": accepted,
        "fallback_cases": len(cases) - accepted,
        "pass_rate": accepted / len(cases),
        "median_generation_s": statistics.median(latencies),
        "max_generation_s": max(latencies),
        "cases": cases,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, allow_nan=False)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
