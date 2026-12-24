"""Cross-platform offline speech synthesis to WAV; text is passed as data."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import wave

WINDOWS_SAPI_SCRIPT = """
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$data = ConvertFrom-Json -InputObject ([Console]::In.ReadToEnd())
$speaker = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $speaker.SetOutputToWaveFile($data.path)
    $speaker.Speak($data.text)
} finally { $speaker.Dispose() }
"""


def select_tts_backend(preferred="auto", piper_model=None):
    """Choose an available offline TTS backend for the current platform."""
    if preferred not in ("auto", "windows_sapi", "piper", "espeak"):
        raise ValueError(f"Unsupported TTS backend: {preferred}")
    if preferred == "windows_sapi":
        if sys.platform != "win32":
            raise RuntimeError("windows_sapi backend requires Windows")
        return "windows_sapi"
    if preferred == "piper":
        if not shutil.which("piper") or not piper_model or not Path(piper_model).is_file():
            raise RuntimeError("piper backend requires the piper executable and a valid .onnx voice model")
        return "piper"
    if preferred == "espeak":
        if not shutil.which("espeak-ng"):
            raise RuntimeError("espeak backend requires espeak-ng on PATH")
        return "espeak"

    # Auto-selection order: Windows SAPI on Windows; Piper (if configured) then eSpeak-NG on Linux.
    if sys.platform == "win32":
        return "windows_sapi"
    if shutil.which("piper") and piper_model and Path(piper_model).is_file():
        return "piper"
    if shutil.which("espeak-ng"):
        return "espeak"
    raise RuntimeError(
        "No offline TTS backend available. On Linux/Jetson install espeak-ng or configure Piper TTS."
    )


def render_speech(text, path, *, backend="auto", piper_model=None):
    if not isinstance(text, str) or not text.strip() or len(text) > 220:
        raise ValueError("Speech must be a nonempty short sentence")
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)

    chosen = select_tts_backend(backend, piper_model=piper_model)
    if chosen == "windows_sapi":
        result = subprocess.run(
            ["powershell.exe", "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", WINDOWS_SAPI_SCRIPT],
            input=json.dumps({"path": str(path), "text": text}),
            capture_output=True,
            text=True,
            timeout=15,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    elif chosen == "piper":
        result = subprocess.run(
            ["piper", "--model", str(Path(piper_model).resolve()), "--output_file", str(path)],
            input=text + "\n",
            capture_output=True,
            text=True,
            timeout=15,
        )
    else:
        result = subprocess.run(
            ["espeak-ng", "-w", str(path), "--stdin"],
            input=text,
            capture_output=True,
            text=True,
            timeout=15,
        )

    if result.returncode:
        raise RuntimeError(f"Speech synthesis failed ({chosen}): " + result.stderr[-500:])
    with wave.open(str(path), "rb") as stream:
        if stream.getnframes() == 0:
            raise RuntimeError("Speech synthesis produced empty audio")
        seconds = stream.getnframes() / stream.getframerate()
    return {"audio_path": str(path), "audio_seconds": seconds, "tts_backend": chosen}
