"""Render current episode warnings asynchronously with cross-platform playback."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

from marvel.actuation.speech import render_speech


class _PlatformPlayer:
    """Non-blocking, preemptible WAV playback on Windows and Linux/Jetson."""

    def __init__(self):
        self._proc = None

    def play(self, audio_path):
        self.stop()
        if sys.platform == "win32":
            import winsound
            winsound.PlaySound(str(audio_path), winsound.SND_FILENAME | winsound.SND_ASYNC)
            return
        if shutil.which("aplay"):
            self._proc = subprocess.Popen(
                ["aplay", "-q", str(audio_path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return
        raise RuntimeError("Audio playback requires Windows or Linux ALSA aplay")

    def stop(self):
        if sys.platform == "win32":
            import winsound
            winsound.PlaySound(None, 0)
            return
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=0.3)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None


class VoiceOutput:
    def __init__(self, folder, speak=False, *, renderer=render_speech,
                 clock=time.monotonic, player=None):
        self.folder, self.speak = Path(folder), speak
        self.renderer, self.clock = renderer, clock
        self._player = player if player is not None else _PlatformPlayer()
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.episode = self.playing = None
        self.submitted = None
        self.ready_audio = None
        self.tone_until = 0.0

    def delay_for_tone(self, lead_s=0.45):
        """Stop active speech and hold new speech until a fixed tone finishes."""
        self.stop_playback()
        self.tone_until = max(self.tone_until, self.clock() + float(lead_s))

    def stop_playback(self):
        if self.playing is not None:
            self._player.stop()
            self.playing = None

    def submit(self, result):
        if result.get("status") != "generated":
            return "ignored"
        if self.future is not None:
            return "busy_dropped"
        self.episode = result.get("episode_id") or result.get("event_id")
        self.submitted = self.clock()
        self.ready_audio = None
        self.future = self.pool.submit(
            self.renderer, result["text"], self.folder / (uuid.uuid4().hex + ".wav")
        )
        return "synthesis_submitted"

    def _is_stale(self, active_episode):
        if self.clock() - self.submitted > 20:
            return True
        # When an episode_id is active, discard if the episode recovered/changed.
        if active_episode is None:
            return True
        return self.episode != active_episode

    def poll(self, active_episode):
        if self.playing is not None and self.playing != active_episode:
            self.stop_playback()

        if self.ready_audio is not None:
            result, episode = self.ready_audio
            if self._is_stale(active_episode):
                self.ready_audio = None
                return dict(status="speech_stale_discarded", episode_id=episode, **result)
            if self.clock() < self.tone_until:
                return None
            self.ready_audio = None
            try:
                self._player.play(result["audio_path"])
                self.playing = episode
                return dict(status="playback_requested", episode_id=episode, **result)
            except Exception as error:
                return dict(status="speech_failed", episode_id=episode, error=str(error)[:500])

        if self.future is None or not self.future.done():
            return None
        future, self.future = self.future, None
        try:
            result = future.result()
            stale = self._is_stale(active_episode)
            status = "speech_stale_discarded" if stale else "speech_rendered"
            if self.speak and not stale:
                if self.clock() < self.tone_until:
                    self.ready_audio = (result, self.episode)
                    return None
                self._player.play(result["audio_path"])
                self.playing = self.episode
                status = "playback_requested"
            return dict(status=status, episode_id=self.episode, **result)
        except Exception as error:
            return dict(status="speech_failed", episode_id=self.episode, error=str(error)[:500])

    def close(self):
        self.stop_playback()
        self.ready_audio = None
        # The TTS subprocess has its own 15 second timeout.
        self.pool.shutdown(wait=True, cancel_futures=True)
