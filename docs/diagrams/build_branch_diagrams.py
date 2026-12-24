"""Generate crisp engineering diagrams for docs/BRANCH_COMPLETE_GUIDE.md."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parents[1] / "assets"
OUT.mkdir(parents=True, exist_ok=True)

BG = "#f6f8fb"
NAVY = "#122b40"
SLATE = "#4b6277"
BLUE = "#1d63b8"
BLUE_BG = "#e9f2fc"
TEAL = "#0c7c7b"
TEAL_BG = "#e6f5f4"
PURPLE = "#6d48a8"
PURPLE_BG = "#f2ecfb"
ORANGE = "#c25e1a"
ORANGE_BG = "#fdf0e6"
RED = "#c63737"
RED_BG = "#fdecec"
GREEN = "#1e824c"
GREEN_BG = "#eaf7ef"
BORDER = "#cfdbe6"


def setup_canvas(width, height, tag, title, subtitle):
    fig, ax = plt.subplots(figsize=(width, height), dpi=180)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    # Top navy bar
    ax.add_patch(FancyBboxPatch((0, 98.2), 100, 1.8, boxstyle="square,pad=0", fc=NAVY, ec="none"))
    ax.text(2.5, 95.3, tag, fontsize=9.5, fontweight="bold", color=TEAL, family="DejaVu Sans")
    ax.text(2.5, 91.2, title, fontsize=17.5, fontweight="bold", color=NAVY, family="DejaVu Sans")
    ax.text(2.5, 87.9, subtitle, fontsize=10.5, color=SLATE, family="DejaVu Sans")
    return fig, ax


def draw_panel(ax, x, y, w, h, title, color, fill):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                fc=fill, ec=color, lw=1.3))
    ax.text(x + 1.2, y + h - 2.3, title, fontsize=9.5, fontweight="bold", color=color, family="DejaVu Sans")


def draw_card(ax, x, y, w, h, title, lines, accent, fill="#ffffff"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=0.9",
                                fc=fill, ec=BORDER, lw=1.1))
    ax.add_patch(FancyBboxPatch((x + 0.15, y + 0.7), 0.45, h - 1.4, boxstyle="round,pad=0,rounding_size=0.2",
                                fc=accent, ec="none"))
    ax.text(x + 1.3, y + h - 2.4, title, fontsize=9.3, fontweight="bold", color=NAVY, family="DejaVu Sans")
    yy = y + h - 4.7
    step = (h - 5.2) / max(len(lines), 1)
    step = min(step, 2.35)
    for line in lines:
        ax.text(x + 1.3, yy, line, fontsize=8.0, color=SLATE, family="DejaVu Sans")
        yy -= step


def arrow(ax, x1, y1, x2, y2, color=SLATE, style="-|>", ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                                 connectionstyle=f"arc3,rad={rad}",
                                 arrowstyle=style, mutation_scale=13,
                                 color=color, lw=1.6, linestyle=ls))


# ---------------------------------------------------------------------------
# Diagram 1: Complete 4-Layer Architecture (arushi/complete-4-layers)
# ---------------------------------------------------------------------------
def build_architecture():
    fig, ax = setup_canvas(
        15, 9.6,
        "MARVEL  /  BRANCH arushi/complete-4-layers",
        "Complete 4-Layer Architecture (Laptop Verified, Jetson Nano Ready)",
        "Deterministic immediate warning runs in parallel with asynchronous local LLM voice reasoning; raw frames never leave perception.",
    )

    # Layer 1: Perception
    draw_panel(ax, 2.5, 43.0, 21.5, 41.5, "1. PERCEPTION", BLUE, BLUE_BG)
    draw_card(ax, 3.8, 72.0, 18.9, 8.8, "Camera / Video / Replay",
              ["LiveCapture (1-slot queue)", "Monotonic read timestamps", "1-frame prefetch for replay"], BLUE)
    draw_card(ax, 3.8, 60.5, 18.9, 9.2, "Opt-In Preprocessing",
              ["Default: raw BGR frame", "--clahe: LAB luminance", "CLAHE for low-light tests"], BLUE)
    draw_card(ax, 3.8, 45.2, 18.9, 13.0, "MediaPipe + Quality Gates",
              ["FaceLandmarker (num_faces=2)", "Single face in driver_roi", "6-pt eyes + mouth + 6-pt pose", "Width-based 1.6w x 0.8w crop", "Exposure / blur / freshness"], BLUE)
    arrow(ax, 13.25, 72.0, 13.25, 69.9, BLUE)
    arrow(ax, 13.25, 60.5, 13.25, 58.4, BLUE)

    # Layer 2: Cognition
    draw_panel(ax, 26.2, 43.0, 28.0, 41.5, "2. COGNITION (3 INDEPENDENT MODES)", TEAL, TEAL_BG)
    draw_card(ax, 27.6, 70.8, 12.0, 10.0, "EAR Branch",
              ["6-pt aspect ratio", "Fixed or personal", "--ear-fit baseline", "Calibrated p_EAR"], TEAL)
    draw_card(ax, 40.8, 70.8, 12.0, 10.0, "CNN Branch",
              ["RGBEyeCNN / MRL", "OpenCV ONNX DNN", "Per-crop norm", "Calibrated p_CNN"], TEAL)
    draw_card(ax, 27.6, 58.6, 25.2, 9.6, "Weighted Fusion & Supporting Signals",
              ["p_fusion = (1-a)*p_EAR + a*p_CNN (a=0.25)",
               "Bilateral: both eyes agree else UNKNOWN",
               "MAR MouthTracker + 6-pt PnP HeadPose"], TEAL)
    draw_card(ax, 27.6, 45.2, 25.2, 11.2, "Temporal Controllers (Per Mode)",
              ["1.5s shut -> ALARM; 0.5s open -> RECOVERED",
               "Gap > 0.25s resets; 2s lost -> UNAVAILABLE",
               "60s ClosureWindow + FatigueState tiers"], TEAL)
    arrow(ax, 33.6, 70.8, 35.0, 68.4, TEAL)
    arrow(ax, 46.8, 70.8, 45.0, 68.4, TEAL)
    arrow(ax, 40.2, 58.6, 40.2, 56.6, TEAL)

    # Layer 3: Reasoning
    draw_panel(ax, 56.4, 43.0, 21.0, 41.5, "3. REASONING (ASYNC LLM)", PURPLE, PURPLE_BG)
    draw_card(ax, 57.7, 70.8, 18.4, 10.0, "Telemetry Prompt Builder",
              ["Confirmed event JSON only", "closure_s, episode_count,", "tier, closure_frac, mouth_n"], PURPLE)
    draw_card(ax, 57.7, 57.8, 18.4, 10.8, "VoiceWorker Process",
              ["local_hf: SmolLM2-360M", "local_chat: llama.cpp/Ollama", "mock: instant test backend", "8s hard timeout / stale drop"], PURPLE)
    draw_card(ax, 57.7, 45.2, 18.4, 10.4, "Safety Validator",
              ["checked_wording() filter", "Blocks negations/diagnosis", "Approved sentence or fixed", "context-aware fallback"], PURPLE)
    arrow(ax, 66.9, 70.8, 66.9, 68.8, PURPLE)
    arrow(ax, 66.9, 57.8, 66.9, 55.8, PURPLE)

    # Layer 4: Actuation
    draw_panel(ax, 79.4, 43.0, 18.1, 41.5, "4. ACTUATION", ORANGE, ORANGE_BG)
    draw_card(ax, 80.6, 69.5, 15.7, 11.3, "Immediate Warning",
              ["FixedAlert (900Hz beep)", "Win: winsound / Linux: aplay", "Opt-in Jetson GpioBuzzer", "Zero LLM dependency"], RED)
    draw_card(ax, 80.6, 56.5, 15.7, 10.8, "Cross-Platform TTS",
              ["Win: Windows SAPI", "Jetson: Piper / eSpeak-NG", "450ms tone lead-time", "Preempts on new alarm"], ORANGE)
    draw_card(ax, 80.6, 45.2, 15.7, 9.2, "Speaker Output",
              ["Async WAV playback", "Stops on RECOVERED", "Logged request status"], ORANGE)
    arrow(ax, 88.45, 56.5, 88.45, 54.6, ORANGE)

    # Cross-layer arrows
    arrow(ax, 24.0, 62.0, 26.2, 62.0, NAVY)
    # Cognition -> Immediate Warning (top route)
    arrow(ax, 52.8, 52.0, 56.4, 52.0, PURPLE)
    # Immediate bypass from Cognition to Actuation via bottom corridor
    ax.plot([40.2, 40.2, 88.45, 88.45], [45.2, 39.2, 39.2, 43.0], color=RED, lw=1.9, ls="--")
    arrow(ax, 88.45, 39.2, 88.45, 43.0, RED)
    ax.text(64.0, 40.0, "IMMEDIATE FIXED ALERT PATH (bypasses LLM completely -> fires at 1.5s)",
            fontsize=8.3, fontweight="bold", color=RED, ha="center", family="DejaVu Sans")
    # Reasoning -> TTS
    arrow(ax, 77.4, 61.5, 79.4, 61.5, ORANGE)

    # Observability & Evaluation Bar at bottom
    draw_panel(ax, 2.5, 8.5, 95.0, 27.5, "OBSERVABILITY, EVALUATION & DEPLOYMENT TOOLCHAIN", NAVY, "#eef2f6")
    draw_card(ax, 4.2, 11.5, 21.5, 20.5, "Live Monitor & Overlay",
              ["draw_monitor() HUD", "3-mode scores & states", "Operational fatigue tier", "MAR + coverage + FPS", "Latest LLM voice status", "Never mutates input frame"], BLUE)
    draw_card(ax, 27.6, 11.5, 21.5, 20.5, "JSONL Logs & HTML Report",
              ["run / observation / voice", "actuation / run_end records", "SHA256 model & config IDs", "Auto standalone HTML page", "SVG eye-state timeline", "Voice latency & pass table"], TEAL)
    draw_card(ax, 51.0, 11.5, 21.5, 20.5, "Blind Event Evaluation",
              ["record_camera_session.py", "review_events.py (blind GUI)", "evaluate_events.py (1-to-1)", "evaluate_study.py (pooled)", "compare_replays.py parity", "Ordered PNG SHA256 lock"], PURPLE)
    draw_card(ax, 74.4, 11.5, 21.5, 20.5, "Laptop -> Jetson Nano",
              ["Same Python contracts", "OpenCV ONNX (no PyTorch)", "jetson_camera_probe.py", "jetson_check.py probes", "local_chat -> llama-server", "Piper / eSpeak + GPIO"], ORANGE)

    ax.text(2.5, 3.0,
            "Verified on Windows laptop (Python 3.11): 287/287 pytest passed  |  SmolLM2-360M strict benchmark: 6/6 (100%) at 2.18s median CPU  |  Physical Jetson Nano testing pending.",
            fontsize=8.6, color=SLATE, family="DejaVu Sans")
    fig.savefig(OUT / "01_four_layer_architecture.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Diagram 2: Real-Time Asynchronous Timeline & Preemption
# ---------------------------------------------------------------------------
def build_timeline():
    fig, ax = setup_canvas(
        14.5, 7.8,
        "MARVEL  /  REAL-TIME CONCURRENCY & ACTUATION FLOW",
        "How Immediate Alerts and Asynchronous LLM Speech Run Without Blocking Vision",
        "Example prolonged eye-closure episode: vision keeps running at ~28 FPS while the beep fires immediately and the LLM speaks ~2 seconds later.",
    )

    lanes = [
        ("Camera + MediaPipe\n+ Cognition Loop\n(Main Process)", 70.0, BLUE, BLUE_BG),
        ("Immediate Tone /\nGPIO Buzzer\n(Audio Thread)", 52.0, RED, RED_BG),
        ("Local LLM Worker\nSmolLM2-360M\n(Child Process)", 34.0, PURPLE, PURPLE_BG),
        ("TTS + Speaker\nWindows SAPI / Piper\n(Voice Thread)", 16.0, ORANGE, ORANGE_BG),
    ]

    # Time axis coordinates: x=22 -> t=0.0s, x=95 -> t=7.0s
    def tx(sec):
        return 22.0 + (sec / 7.0) * 73.0

    # Grid lines
    for sec in range(0, 8):
        x = tx(sec)
        ax.plot([x, x], [10.5, 81.5], color="#dce4ec", lw=1.0, ls="--", zorder=0)
        ax.text(x, 82.5, f"t = {sec}.0 s", fontsize=8.8, fontweight="bold", color=NAVY, ha="center")

    for label, y, color, bg in lanes:
        ax.add_patch(FancyBboxPatch((2.5, y - 4.5), 17.5, 11.5, boxstyle="round,pad=0.2,rounding_size=0.8",
                                    fc=bg, ec=color, lw=1.2))
        ax.text(11.25, y + 1.2, label, fontsize=8.6, fontweight="bold", color=color,
                ha="center", va="center", family="DejaVu Sans")
        ax.plot([20.5, 96.5], [y + 1.2, y + 1.2], color="#e1e8f0", lw=1.0, zorder=0)

    def bar(y, t0, t1, text, fc, ec, text_color="#ffffff", fontsize=8.0):
        x0, x1 = tx(t0), tx(t1)
        ax.add_patch(FancyBboxPatch((x0, y - 2.6), x1 - x0, 7.6, boxstyle="round,pad=0.1,rounding_size=0.6",
                                    fc=fc, ec=ec, lw=1.2, zorder=3))
        ax.text((x0 + x1) / 2, y + 1.2, text, fontsize=fontsize, fontweight="bold",
                color=text_color, ha="center", va="center", zorder=4, family="DejaVu Sans")

    # Lane 1: Vision loop never blocks!
    bar(70.0, 0.0, 1.5, "CLOSURE_PENDING\n(timing 0 -> 1.5s)", "#d9822b", ORANGE)
    bar(70.0, 1.5, 5.2, "ALARM ACTIVE  —  CV keeps running unblocked (~28 FPS)", RED, "#9e2525")
    bar(70.0, 5.2, 5.7, "Reopen\n0.5s", "#2b8a57", GREEN, fontsize=7.5)
    bar(70.0, 5.7, 7.0, "RECOVERED -> OPEN", GREEN, "#166238")

    # Lane 2: Fixed Alert
    bar(52.0, 1.5, 1.95, "900Hz\nBeep", RED, "#9e2525", fontsize=7.6)
    ax.text(tx(2.05), 53.2, "Immediate warning fires at 1.50s (0ms LLM wait)", fontsize=8.2, color=RED, fontweight="bold")

    # Lane 3: LLM Worker
    bar(34.0, 1.5, 3.65, "SmolLM2-360M (~2.15s CPU)\n+ checked_wording() PASS", PURPLE, "#4d2f7d")
    ax.text(tx(3.75), 35.2, "Returns validated sentence ->\n\"Please pull over when safe and take a break.\"",
            fontsize=8.0, color=PURPLE, fontweight="bold", va="center")

    # Lane 4: TTS + Speaker
    bar(16.0, 3.65, 4.05, "SAPI\nWAV", "#d9822b", ORANGE, fontsize=7.5)
    bar(16.0, 4.05, 5.7, "Speaker plays voice warning", ORANGE, "#994810")
    bar(16.0, 5.7, 7.0, "Auto-stop on RECOVERED", "#d5dde5", SLATE, text_color=NAVY, fontsize=7.7)

    # Vertical handoff arrows
    arrow(ax, tx(1.5), 67.2, tx(1.5), 56.2, RED)
    arrow(ax, tx(1.5), 67.2, tx(1.5), 38.2, PURPLE, ls="--")
    arrow(ax, tx(3.65), 31.2, tx(3.65), 20.2, ORANGE)
    arrow(ax, tx(5.7), 67.2, tx(5.7), 20.2, GREEN, ls=":")

    # Key callout box
    ax.add_patch(FancyBboxPatch((2.5, 2.2), 94.0, 6.2, boxstyle="round,pad=0.2,rounding_size=0.8",
                                fc="#ffffff", ec=BORDER, lw=1.1))
    ax.text(4.0, 5.3,
            "Safety invariants:  (1) Fixed beep fires at t=1.50s even if LLM is loading, slow (>8s timeout), or fails validation.  "
            "(2) A 450ms lead window prevents beep/speech collision.\n"
            "(3) If the driver reopens eyes for 0.5s before speech plays, VoiceWorker / VoiceOutput discards the stale alert automatically.",
            fontsize=8.3, color=NAVY, va="center", family="DejaVu Sans")

    fig.savefig(OUT / "02_llm_actuation_timeline.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Diagram 3: Measured SmolLM2-360M-Instruct Benchmark Results (CPU)
# ---------------------------------------------------------------------------
def build_llm_benchmark():
    fig = plt.figure(figsize=(14.5, 6.8), dpi=180)
    fig.patch.set_facecolor(BG)

    # Header text
    fig.text(0.03, 0.94, "MARVEL  /  MEASURED REASONING LAYER BENCHMARK (CPU)", fontsize=9.5, fontweight="bold", color=TEAL)
    fig.text(0.03, 0.88, "SmolLM2-360M-Instruct: Validation Pass Rate & Generation Latency Across 6 Scenarios",
             fontsize=15.5, fontweight="bold", color=NAVY)
    fig.text(0.03, 0.835, "Measured locally on Windows CPU (PyTorch 2.14, deterministic decoding, --strict-allowlist) — zero internet, zero API keys.",
             fontsize=9.8, color=SLATE)

    # Left subplot: Pass rate progression
    ax1 = fig.add_axes([0.06, 0.16, 0.27, 0.58])
    ax1.set_facecolor("#ffffff")
    stages = ["Before\n(9ef6236)", "Early Draft\n(prompt echo)", "Final 1-Shot\n(this branch)"]
    pass_rates = [0.0, 33.3, 100.0]
    colors = [RED, ORANGE, GREEN]
    bars = ax1.bar(stages, pass_rates, color=colors, width=0.52, edgecolor="none", zorder=3)
    ax1.set_ylim(0, 120)
    ax1.set_ylabel("Strict Validation Pass Rate (%)", fontsize=9.5, fontweight="bold", color=NAVY)
    ax1.set_title("Strict Safety Validator Pass Rate", fontsize=11, fontweight="bold", color=NAVY, pad=10)
    ax1.grid(axis="y", color="#e4ebf2", linestyle="--", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for b, val, lbl in zip(bars, pass_rates, ["0%\n(0/1)", "33%\n(1/3)", "100%\n(6/6)"]):
        ax1.text(b.get_x() + b.get_width() / 2, val + 3.5, lbl, ha="center", va="bottom",
                 fontsize=9.5, fontweight="bold", color=NAVY)

    # Right subplot: Per-scenario CPU latency vs 1-3s target
    ax2 = fig.add_axes([0.52, 0.16, 0.45, 0.58])
    ax2.set_facecolor("#ffffff")
    cases = [
        "Monitoring Unavailable",
        "First Closure (1.5s)",
        "Extended Closure (3.0s)",
        "Repeated Closure (2nd)",
        "Repeated Severe (3rd)",
        "Closure + Mouth Open",
    ]
    latencies = [1.56, 1.70, 2.11, 2.25, 2.25, 2.50]
    y_pos = range(len(cases))
    ax2.axvspan(1.0, 3.0, color=GREEN_BG, alpha=0.85, zorder=0, label="Proposal target band (1.0 - 3.0 s)")
    ax2.axvline(3.0, color=GREEN, ls="--", lw=1.3, zorder=1)
    ax2.axvline(2.18, color=PURPLE, ls=":", lw=1.6, zorder=4, label="Measured median (2.18 s)")
    hbars = ax2.barh(y_pos, latencies, color=BLUE, height=0.56, zorder=3)
    ax2.set_yticks(list(y_pos))
    ax2.set_yticklabels(cases, fontsize=9.0, color=NAVY, fontweight="bold")
    ax2.set_xlim(0, 3.45)
    ax2.set_xlabel("CPU Generation Time (seconds)", fontsize=9.5, fontweight="bold", color=NAVY)
    ax2.set_title("Per-Scenario Generation Latency (All 6/6 Accepted)", fontsize=11, fontweight="bold", color=NAVY, pad=10)
    ax2.grid(axis="x", color="#e4ebf2", linestyle="--", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for b, val in zip(hbars, latencies):
        ax2.text(val + 0.06, b.get_y() + b.get_height() / 2, f"{val:.2f} s  (PASS)",
                 va="center", fontsize=8.5, fontweight="bold", color=NAVY)
    ax2.legend(loc="lower right", fontsize=8.3, frameon=True, facecolor="#ffffff", edgecolor=BORDER)

    fig.text(0.03, 0.04,
             "Source: reports/local/llm_benchmark_1shot_v2.json (24 Dec 2026). Model load time: 7.88s once in background worker. Windows SAPI synthesis: ~0.4s -> 3.17s spoken WAV.",
             fontsize=8.4, color=SLATE)
    fig.savefig(OUT / "03_llm_benchmark_results.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Diagram 4: Operational Fatigue State Machine & Fusion Trade-off
# ---------------------------------------------------------------------------
def build_state_and_fusion():
    fig, ax = setup_canvas(
        15, 8.2,
        "MARVEL  /  COGNITION STATE MACHINE & 3-MODE COMPARISON",
        "Operational Closure-Burden Tiers (Hysteresis) and EAR / CNN / Fusion Evidence",
        "Immediate prolonged-closure detection always overrides the rolling 60s window; missing evidence stays UNKNOWN rather than fabricating safety.",
    )

    # Left half: FatigueState diagram
    draw_panel(ax, 2.5, 11.0, 52.5, 73.5, "OPERATIONAL CLOSURE-BURDEN TIERS (FatigueState)", TEAL, TEAL_BG)

    draw_card(ax, 5.0, 66.0, 21.0, 12.0, "INSUFFICIENT_WINDOW",
              ["Warm-up before 60s window", "reaches >= 80% valid coverage", "(Alert still fires immediately!)"], SLATE)
    draw_card(ax, 31.5, 66.0, 21.0, 12.0, "UNKNOWN",
              ["No face / 2 faces / bad eye /", "disagreement / gap > 0.25s", "Never clears an active alarm"], ORANGE)

    draw_card(ax, 5.0, 47.0, 21.0, 12.5, "LOW_CLOSURE_BURDEN",
              ["Alert proxy (fraction <= 0.10)", "Requires recover_s = 3.0s", "sustained low closure to return"], GREEN, GREEN_BG)
    draw_card(ax, 31.5, 47.0, 21.0, 12.5, "ELEVATED_CLOSURE_BURDEN",
              ["Mild Fatigue proxy (>= 0.20)", "Requires hold_s = 2.0s", "Prevents single-frame flicker"], BLUE, BLUE_BG)

    draw_card(ax, 5.0, 28.0, 21.0, 12.5, "HIGH_CLOSURE_BURDEN",
              ["Drowsy proxy (>= 0.35)", "Requires hold_s = 2.0s", "Escalates LLM alert wording"], ORANGE, ORANGE_BG)
    draw_card(ax, 31.5, 28.0, 21.0, 12.5, "PROLONGED_CLOSURE",
              ["Microsleep alert proxy", "IMMEDIATE override when", "Trigger alarm_active = True"], RED, RED_BG)

    arrow(ax, 15.5, 66.0, 15.5, 59.8, GREEN)
    arrow(ax, 26.2, 54.5, 31.3, 54.5, BLUE)
    ax.text(28.75, 56.2, ">=0.20\n(2s)", fontsize=7.5, ha="center", color=BLUE, fontweight="bold")
    arrow(ax, 31.3, 50.8, 26.2, 50.8, GREEN)
    ax.text(28.75, 46.2, "<=0.10\n(3s)", fontsize=7.5, ha="center", color=GREEN, fontweight="bold")
    arrow(ax, 36.0, 46.8, 21.0, 40.8, ORANGE)
    ax.text(29.8, 42.3, ">=0.35 (2s)", fontsize=7.5, ha="center", color=ORANGE, fontweight="bold")
    arrow(ax, 26.2, 34.0, 31.3, 34.0, RED, ls="--")
    ax.text(28.75, 35.8, "1.5s shut", fontsize=7.5, ha="center", color=RED, fontweight="bold")
    arrow(ax, 42.0, 66.0, 42.0, 59.8, ORANGE, ls=":")

    ax.add_patch(FancyBboxPatch((5.0, 13.5), 47.5, 11.2, boxstyle="round,pad=0.2,rounding_size=0.8",
                                fc="#ffffff", ec=BORDER, lw=1.0))
    ax.text(6.3, 21.5, "Supporting MAR Mouth Tracker (src/marvel/cognition/mouth.py)", fontsize=8.8, fontweight="bold", color=NAVY)
    ax.text(6.3, 18.2, "MAR >= 0.60 for >= 1.2s -> logs PROLONGED_MOUTH_OPENING (is_yawn_diagnosis=False).", fontsize=8.0, color=SLATE)
    ax.text(6.3, 15.3, "Recent 120s count is passed to the LLM for richer context, but NEVER triggers the eye alarm.", fontsize=8.0, color=SLATE)

    # Right half: 3-Mode Comparison Summary
    draw_panel(ax, 57.5, 11.0, 40.0, 73.5, "3-MODE WEBCAM COMPARISON (114 PAIRS)", BLUE, BLUE_BG)

    methods = [
        ("Old IR MRL CNN\n(domain shift)", 0, 16, RED, "0 / 16 closed (0%)  |  Failed RGB transfer"),
        ("RGB Eye CNN\n(CEW + RT-BENE)", 10, 16, PURPLE, "10 / 16 closed (62.5%)  |  0 / 98 false"),
        ("Geometric EAR\n(Default Alert)", 11, 16, BLUE, "11 / 16 closed (68.8%)  |  0 / 98 false"),
        ("Weighted Fusion\n(75% EAR + 25% CNN)", 12, 16, GREEN, "12 / 16 closed (75.0%)  |  0 / 98 false"),
    ]
    yy = 71.0
    for name, found, total, col, caption in methods:
        ax.text(59.5, yy + 3.2, name, fontsize=8.8, fontweight="bold", color=NAVY)
        # Bar background
        ax.add_patch(FancyBboxPatch((59.5, yy - 1.2), 35.5, 3.2, boxstyle="round,pad=0,rounding_size=0.4",
                                    fc="#ffffff", ec=BORDER, lw=1.0))
        fill_w = max(0.6, 35.5 * (found / total)) if found > 0 else 0.0
        if fill_w > 0:
            ax.add_patch(FancyBboxPatch((59.5, yy - 1.2), fill_w, 3.2, boxstyle="round,pad=0,rounding_size=0.4",
                                        fc=col, ec="none"))
        ax.text(59.5, yy - 3.7, caption, fontsize=7.9, color=SLATE)
        yy -= 12.2

    ax.add_patch(FancyBboxPatch((59.5, 13.5), 35.5, 13.5, boxstyle="round,pad=0.2,rounding_size=0.8",
                                fc="#ffffff", ec=BORDER, lw=1.0))
    ax.text(60.8, 24.3, "Why EAR stays default for now:", fontsize=8.8, fontweight="bold", color=NAVY)
    ax.text(60.8, 21.1, "• Single calibration participant (16 closed pairs).", fontsize=7.9, color=SLATE)
    ax.text(60.8, 18.2, "• 1-pair fusion lead is too small to switch defaults.", fontsize=7.9, color=SLATE)
    ax.text(60.8, 15.3, "• Next: blind multi-participant study (review_events.py).", fontsize=7.9, color=SLATE)

    ax.text(2.5, 4.0,
            "Note: Operational tier names represent observed closure burden, not clinical fatigue diagnoses. Replay endurance (17,390 frames): 28.86ms p95 processing, 0 decision mismatches.",
            fontsize=8.4, color=SLATE, family="DejaVu Sans")
    fig.savefig(OUT / "04_fatigue_state_and_fusion_flow.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    build_architecture()
    build_timeline()
    build_llm_benchmark()
    build_state_and_fusion()
    print("Generated 4 diagrams in", OUT)
