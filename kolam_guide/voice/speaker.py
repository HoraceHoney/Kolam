"""Non-blocking offline pyttsx3 voice coach."""

from __future__ import annotations

import queue
import threading
from typing import Callable


class VoiceCoach:
    """Speaks step instructions on a background thread without blocking the UI."""

    def __init__(self, rate: int = 165) -> None:
        self._rate = rate
        self._muted = False
        self._queue: queue.Queue[tuple[str, Callable[[], None] | None]] = queue.Queue()
        self._stop_event = threading.Event()
        self._engine = None
        self._available = True
        self._worker = threading.Thread(target=self._run_loop, daemon=True)
        self._worker.start()

    @property
    def is_muted(self) -> bool:
        return self._muted

    def set_muted(self, muted: bool) -> None:
        self._muted = muted
        if muted:
            self.stop()

    def set_rate(self, rate: int) -> None:
        self._rate = max(90, min(260, int(rate)))

    def speak(self, text: str, on_done: Callable[[], None] | None = None) -> None:
        """Clear pending speech and speak the given text."""
        self._drain_queue()
        if self._muted or not text.strip() or not self._available:
            if on_done is not None:
                on_done()
            return
        self._queue.put((text, on_done))

    def stop(self) -> None:
        """Stop any currently queued or active speech."""
        self._drain_queue()
        engine = self._engine
        if engine is not None:
            try:
                engine.stop()
            except Exception:
                pass

    def close(self) -> None:
        self._stop_event.set()
        self.stop()
        self._queue.put(("", None))

    def _drain_queue(self) -> None:
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def _run_loop(self) -> None:
        try:
            import pyttsx3

            engine = pyttsx3.init()
            self._engine = engine
        except Exception:
            self._available = False
            return

        while not self._stop_event.is_set():
            try:
                text, on_done = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue

            if self._stop_event.is_set() or not text:
                continue

            if not self._muted:
                try:
                    engine.setProperty("rate", self._rate)
                    engine.say(text)
                    engine.runAndWait()
                except Exception:
                    pass

            if on_done is not None and not self._stop_event.is_set():
                try:
                    on_done()
                except Exception:
                    pass
