"""Opt-in non-blocking GPIO buzzer adapter for Jetson Nano hardware.

Disabled by default. Never hardcodes a GPIO pin or assumes a circuit: the user
must pass an explicitly reviewed BOARD pin number and drive the piezo buzzer
through an appropriate transistor/driver stage.
"""
from concurrent.futures import ThreadPoolExecutor
import math
import time


class GpioBuzzer:
    """Non-blocking GPIO pulse adapter matching the FixedAlert contract."""

    def __init__(self, pin, *, pulse_s=0.4, dry_run=False, gpio_module=None):
        if not isinstance(pin, int) or isinstance(pin, bool) or pin < 1:
            raise ValueError("GPIO pin must be a positive BOARD integer pin number")
        if not math.isfinite(pulse_s) or not 0.05 <= pulse_s <= 5.0:
            raise ValueError("pulse_s must be in [0.05, 5.0]")
        self.pin = pin
        self.pulse_s = float(pulse_s)
        self.dry_run = bool(dry_run)
        self.gpio = None
        if not self.dry_run:
            if gpio_module is not None:
                self.gpio = gpio_module
            else:
                try:
                    import Jetson.GPIO as gpio
                except ImportError as error:
                    raise RuntimeError(
                        "Jetson.GPIO is unavailable; use dry_run=True on a laptop"
                    ) from error
                self.gpio = gpio
            self.gpio.setmode(self.gpio.BOARD)
            self.gpio.setup(self.pin, self.gpio.OUT, initial=self.gpio.LOW)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="marvel_gpio")
        self.future = None
        self.event_id = None
        self.last_submitted = None
        self.closed = False

    def _pulse(self):
        if self.dry_run:
            time.sleep(min(self.pulse_s, 0.01))
            return "gpio_dry_run_pulsed"
        try:
            self.gpio.output(self.pin, self.gpio.HIGH)
            time.sleep(self.pulse_s)
        finally:
            self.gpio.output(self.pin, self.gpio.LOW)
        return "gpio_pulsed"

    def submit(self, event):
        if self.closed:
            raise RuntimeError("GPIO buzzer closed")
        if event.get("kind") != "PROLONGED_CLOSURE":
            return "not_a_closure_alert"
        if event["event_id"] == self.last_submitted:
            return "duplicate_ignored"
        if self.future is not None:
            return "busy_dropped"
        self.last_submitted = self.event_id = event["event_id"]
        self.future = self.pool.submit(self._pulse)
        return "gpio_requested"

    def poll(self):
        if self.future is None or not self.future.done():
            return None
        try:
            status = self.future.result()
            result = {"event_id": self.event_id, "status": status, "pin": self.pin}
        except Exception as error:
            result = {
                "event_id": self.event_id,
                "status": "gpio_failed",
                "pin": self.pin,
                "error": str(error),
            }
        self.future = self.event_id = None
        return result

    def close(self):
        if not self.closed:
            self.closed = True
            self.pool.shutdown(wait=True)
            if self.gpio is not None:
                try:
                    self.gpio.output(self.pin, self.gpio.LOW)
                finally:
                    self.gpio.cleanup(self.pin)
