"""Pinned offline & local-server text generation. Cannot decide whether to alert."""
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import time
import urllib.request
from urllib.parse import urlparse

from .prompt_builder import (
    ALL_APPROVED_WARNINGS,
    FALLBACK,
    UNAVAILABLE_FALLBACK,
    WARNINGS,
    WARNINGS_BY_SCENARIO,
    build_messages,
    checked_wording,
    classify_scenario,
    fallback_for_event,
    validate_event,
)

MODEL_ID = "HuggingFaceTB/SmolLM2-360M-Instruct"
REVISION = "a10cc1512eabd3dde888204e902eca88bddb4951"

__all__ = [
    "ALL_APPROVED_WARNINGS",
    "FALLBACK",
    "UNAVAILABLE_FALLBACK",
    "MODEL_ID",
    "REVISION",
    "WARNINGS",
    "WARNINGS_BY_SCENARIO",
    "LocalGenerator",
    "LocalChatGenerator",
    "MockGenerator",
    "checked_wording",
    "classify_scenario",
    "create_generator",
    "fallback_for_event",
    "validate_event",
]


def _is_local_url(endpoint):
    url = urlparse(endpoint)
    if url.scheme not in ("http", "https") or url.username or url.password or not url.hostname:
        return False
    host = url.hostname
    if host == "localhost":
        return True
    try:
        address = ipaddress.ip_address(host)
        return address.is_loopback or address.is_private
    except ValueError:
        return False


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class MockGenerator:
    """Deterministic instant backend for contract testing and offline demos."""

    def __init__(self, *, allow_validated_freeform=False):
        self.allow_validated_freeform = allow_validated_freeform

    def generate(self, event):
        validate_event(event)
        started = time.perf_counter()
        scenario = classify_scenario(event)
        raw = WARNINGS_BY_SCENARIO[scenario][0]
        text, source = checked_wording(
            raw, event["kind"], allow_validated_freeform=self.allow_validated_freeform
        )
        return dict(
            event_id=event["event_id"],
            episode_id=event.get("episode_id"),
            text=text,
            source="mock" if source == "local_llm" else source,
            raw_text=raw,
            scenario=scenario,
            generation_s=time.perf_counter() - started,
            model="mock",
            revision="mock",
            device="cpu",
        )


class LocalGenerator:
    """Pinned offline HuggingFace SmolLM2-360M-Instruct generator."""

    def __init__(self, folder, device=None, *, allow_validated_freeform=True):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        folder = Path(folder)
        manifest = json.loads((folder / "model-manifest.json").read_text(encoding="utf-8"))
        if (manifest.get("repo") != MODEL_ID or manifest.get("revision") != REVISION
                or manifest.get("status") != "download_complete"):
            raise ValueError("Expected the pinned, completely downloaded voice model")
        for name, expected in manifest["files"].items():
            if Path(name).name != name:
                raise ValueError("Invalid model manifest filename")
            with (folder / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError("Model asset hash mismatch: " + name)
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.allow_validated_freeform = allow_validated_freeform
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cpu":
            torch.set_num_threads(min(4, os.cpu_count() or 2))
        self.tokenizer = AutoTokenizer.from_pretrained(
            folder, local_files_only=True, trust_remote_code=False
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            folder,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            dtype=torch.float16 if self.device == "cuda" else torch.float32,
        ).to(self.device).eval()

    def generate(self, event):
        validate_event(event)
        scenario = classify_scenario(event)
        messages = build_messages(event)
        inputs = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).to(self.device)
        start = time.perf_counter()
        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=40,
                do_sample=False,
                use_cache=True,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        raw = self.tokenizer.decode(
            output[0, inputs["input_ids"].shape[-1]:], skip_special_tokens=True
        ).strip()
        # Take only the first non-empty line if the small model emitted trailing newlines.
        first_line = next((line.strip() for line in raw.splitlines() if line.strip()), raw)
        elapsed = time.perf_counter() - start
        text, source = checked_wording(
            first_line, event["kind"], allow_validated_freeform=self.allow_validated_freeform
        )
        return dict(
            event_id=event["event_id"],
            episode_id=event.get("episode_id"),
            text=text,
            source=source,
            raw_text=raw,
            scenario=scenario,
            generation_s=elapsed,
            model=MODEL_ID,
            revision=REVISION,
            device=self.device,
        )


class LocalChatGenerator:
    """Local-only OpenAI-compatible HTTP client (llama.cpp server / Ollama).

    Designed for Jetson Nano 4-bit GGUF inference or companion-device offload
    on the local network. Rejects public hosts, embedded credentials, proxies,
    redirects and oversized responses.
    """

    def __init__(self, endpoint, model_name, *, timeout_s=5.0, allow_validated_freeform=True):
        if not endpoint or not isinstance(endpoint, str) or not _is_local_url(endpoint):
            raise ValueError("Configure an explicit local HTTP endpoint without embedded credentials")
        if not model_name or not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("Local chat backend requires a configured model name")
        if timeout_s <= 0:
            raise ValueError("HTTP timeout must be positive")
        self.endpoint = endpoint
        self.model_name = model_name.strip()
        self.timeout_s = float(timeout_s)
        self.allow_validated_freeform = allow_validated_freeform

    def generate(self, event):
        validate_event(event)
        scenario = classify_scenario(event)
        messages = build_messages(event)
        body = json.dumps(
            {
                "model": self.model_name,
                "messages": messages,
                "temperature": 0,
                "max_tokens": 48,
                "stream": False,
            },
            allow_nan=False,
        ).encode("utf-8")
        request = urllib.request.Request(
            self.endpoint,
            data=body,
            headers={"Content-Type": "application/json"},
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
        start = time.perf_counter()
        with opener.open(request, timeout=self.timeout_s) as response:
            raw_bytes = response.read(32769)
        if len(raw_bytes) > 32768:
            raise ValueError("LLM response too large")
        payload = json.loads(raw_bytes.decode("utf-8"))
        raw = str(payload["choices"][0]["message"]["content"]).strip()
        first_line = next((line.strip() for line in raw.splitlines() if line.strip()), raw)
        elapsed = time.perf_counter() - start
        text, source = checked_wording(
            first_line, event["kind"], allow_validated_freeform=self.allow_validated_freeform
        )
        return dict(
            event_id=event["event_id"],
            episode_id=event.get("episode_id"),
            text=text,
            source="local_chat" if source == "local_llm" else source,
            raw_text=raw,
            scenario=scenario,
            generation_s=elapsed,
            model=self.model_name,
            revision="local_chat",
            device="local_server",
        )


def create_generator(backend="local_hf", *, folder=None, endpoint=None, model_name=None,
                     device=None, timeout_s=5.0, allow_validated_freeform=True):
    """Instantiate the selected reasoning backend."""
    if backend == "local_hf":
        if folder is None:
            raise ValueError("local_hf backend requires a model folder")
        return LocalGenerator(
            folder, device=device, allow_validated_freeform=allow_validated_freeform
        )
    if backend == "local_chat":
        return LocalChatGenerator(
            endpoint,
            model_name,
            timeout_s=timeout_s,
            allow_validated_freeform=allow_validated_freeform,
        )
    if backend == "mock":
        return MockGenerator(allow_validated_freeform=allow_validated_freeform)
    raise ValueError(f"Unknown reasoning backend: {backend}")
