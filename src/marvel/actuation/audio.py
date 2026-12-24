"""One bounded fixed tone in a worker; capture never waits for playback."""
from concurrent.futures import ThreadPoolExecutor
import math
import shutil
import struct
import subprocess
import sys


def windows_tone():
    import winsound
    winsound.Beep(900, 400)


def alsa_tone():
    """400 ms mono PCM. Use the board's configured default ALSA output."""
    samples = (round(5000 * math.sin(2 * math.pi * 900 * i / 16000))
               for i in range(6400))
    subprocess.run(["aplay", "-q", "-t", "raw", "-f", "S16_LE", "-c", "1", "-r", "16000"],
                   input=struct.pack("<6400h", *samples), check=True, timeout=3)


def system_player():
    if sys.platform == "win32":
        return windows_tone
    if sys.platform.startswith("linux") and shutil.which("aplay"):
        return alsa_tone
    raise RuntimeError("Tone playback needs Windows or Linux with ALSA aplay")


class FixedAlert:
    def __init__(self, player=None):
        self.player = player or system_player()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="marvel_audio")
        self.future = None
        self.event_id = self.last_submitted = None
        self.closed = False

    def submit(self, event):
        if self.closed:
            raise RuntimeError("Audio worker closed")
        if event["kind"] != "PROLONGED_CLOSURE":
            return "not_a_closure_alert"
        if event["event_id"] == self.last_submitted:
            return "duplicate_ignored"
        # A result must be polled before accepting another event. No queued backlog.
        if self.future is not None:
            return "busy_dropped"
        self.last_submitted = self.event_id = event["event_id"]
        self.future = self.pool.submit(self.player)
        return "sound_requested"

    def poll(self):
        if self.future is None or not self.future.done():
            return None
        try:
            self.future.result()
            result = {"event_id": self.event_id, "status": "playback_call_completed"}
        except Exception as error:
            result = {"event_id": self.event_id, "status": "playback_failed", "error": str(error)}
        self.future = self.event_id = None
        return result

    def close(self):
        if not self.closed:
            self.closed = True
            self.pool.shutdown(wait=True)
