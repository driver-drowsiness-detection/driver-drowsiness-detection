"""Optional speech consumes confirmed events independently of the fixed tone."""
from .voice import VoiceOutput
from marvel.reasoning.local_model import fallback_for_event, validate_event
from marvel.reasoning.prompt_builder import SUPPORTED_KINDS


class SpeechAlerts:
    def __init__(self, folder, model=None, *, backend="local_hf", endpoint=None,
                 model_name=None, output=None, worker=None):
        self.output = output if output is not None else VoiceOutput(folder, speak=True)
        self.worker = worker
        if self.worker is None and (model is not None or backend in ("local_chat", "mock")):
            from marvel.reasoning.worker import VoiceWorker
            self.worker = VoiceWorker(
                model,
                backend=backend,
                endpoint=endpoint,
                model_name=model_name,
            )
        self.pending = None

    def on_fixed_tone(self, lead_s=0.45):
        """Preempt active speech so a new immediate fixed tone is heard clearly."""
        if hasattr(self.output, "delay_for_tone"):
            self.output.delay_for_tone(lead_s)

    def _fixed(self, event):
        return self.output.submit(
            dict(
                status="generated",
                text=fallback_for_event(event),
                episode_id=event.get("episode_id"),
                event_id=event["event_id"],
                source="fixed_fallback",
            )
        )

    def submit(self, event):
        if event.get("kind") not in SUPPORTED_KINDS:
            return "ignored"
        validate_event(event)
        if self.worker is None:
            return self._fixed(event)
        status = self.worker.submit(event)
        if status == "submitted":
            self.pending = dict(event)
            return status
        if status in ("not_ready", "unavailable"):
            return "fallback:" + self._fixed(event)
        return status

    def poll(self, active_episode):
        records = []
        if self.worker:
            result = self.worker.poll(active_episode)
            if result:
                records.append(result)
                if result["status"] == "generated":
                    records.append(
                        dict(
                            status=self.output.submit(result),
                            episode_id=result.get("episode_id"),
                            event_id=result.get("event_id"),
                        )
                    )
                    self.pending = None
                elif result["status"] in ("generation_timeout", "startup_timeout", "worker_exited", "failed"):
                    pending_key = (
                        (self.pending.get("episode_id") or self.pending.get("event_id"))
                        if self.pending else None
                    )
                    if self.pending and active_episode is not None and pending_key == active_episode:
                        records.append(dict(status="fallback:" + self._fixed(self.pending)))
                    self.pending = None
                elif result["status"] == "stale_discarded":
                    self.pending = None
        completed = self.output.poll(active_episode)
        if completed:
            records.append(completed)
        return records

    def close(self):
        try:
            if self.worker:
                self.worker.close()
        finally:
            self.output.close()
