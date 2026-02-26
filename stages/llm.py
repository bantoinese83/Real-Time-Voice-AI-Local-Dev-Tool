"""
llm.py — LLM Inference stage (Ollama streaming).

Consumes transcribed text from the STT stage, streams tokens from
Ollama's /api/chat endpoint via SSE, and pushes complete sentences
to the TTS queue as soon as sentence boundaries are detected.

Key latency optimisations:
  - Drains stale text from the input queue to skip outdated transcripts.
  - Cancels in-flight generation before starting a new one.
  - Uses keep_alive to prevent Ollama from unloading the model.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from datetime import datetime
from typing import TYPE_CHECKING, Any

import httpx

from stages.base import PipelineStage

if TYPE_CHECKING:
    import threading
    from collections.abc import Callable

    from config import LLMConfig

logger = logging.getLogger(__name__)


class ChatMessage:
    """A single message in the conversation history."""

    __slots__ = ("role", "content")

    def __init__(self, role: str, content: str) -> None:
        self.role = role
        self.content = content

    def to_dict(self) -> dict[str, str]:
        """Convert message to dictionary for API calls."""
        return {"role": self.role, "content": self.content}


class LLMClient(PipelineStage):
    """
    Async streaming client for Ollama's chat API.

    Streams tokens incrementally and pushes completed sentences to
    the TTS output queue for low-latency audio synthesis.
    """

    __slots__ = (
        "_cfg",
        "_in_q",
        "_out_q",
        "_interrupt",
        "_history",
        "_memory",
        "_client",
        "_task",
        "_current_generation",
        "_on_sentence_cb",
        "_playback_active",
        "_session_context",
    )

    def __init__(
        self,
        config: LLMConfig,
        in_queue: asyncio.Queue[str],
        out_queue: asyncio.Queue[str],
        interrupt_event: threading.Event,
        on_sentence_callback: Callable[[str], None] | None = None,
    ) -> None:
        self._cfg = config
        self._in_q = in_queue
        self._out_q = out_queue
        self._interrupt = interrupt_event
        self._on_sentence_cb = on_sentence_callback

        self._history: list[ChatMessage] = []
        self._memory = None
        try:
            from utils.memory import SessionMemory
            self._memory = SessionMemory()
            self._load_memory()
        except ImportError:
            logger.warning("Session memory not available (utils.memory missing)")
        self._client: httpx.AsyncClient | None = None
        self._task: asyncio.Task | None = None
        self._current_generation: asyncio.Task | None = None
        self._playback_active: bool = False
        self._session_context: dict[str, Any] = {
            "conversation_turn": 0,
            "barge_ins_detected": 0,
            "recent_soft_interrupts": 0,
        }

    @property
    def history(self) -> list[ChatMessage]:
        """Returns the current conversation history."""
        return self._history

    # ── Lifecycle ───────────────────────────────────────────────────────
    async def start(self) -> None:
        """Open HTTP client and begin processing user messages."""
        self._client = httpx.AsyncClient(
            base_url=self._cfg.base_url,
            timeout=httpx.Timeout(self._cfg.timeout_seconds, connect=10.0),
            limits=httpx.Limits(max_connections=2, max_keepalive_connections=2),
        )
        # Pre-warm the model in Ollama so first request is instant
        asyncio.create_task(self._preload_model())
        self._task = asyncio.create_task(self._run(), name="llm-loop")
        logger.info("LLM client started (model=%s)", self._cfg.model)

    async def stop(self) -> None:
        """Shutdown gracefully."""
        if self._current_generation:
            self._current_generation.cancel()
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        if self._client:
            await self._client.aclose()
        logger.info("LLM client stopped")

    async def _preload_model(self) -> None:
        """Send a keep-alive request to Ollama to pre-load the model."""
        if self._client is None:
            return
        try:
            await self._client.post(
                "/api/chat",
                json={
                    "model": self._cfg.model,
                    "messages": [],
                    "keep_alive": "10m",
                },
            )
            logger.debug("LLM model pre-loaded in Ollama")
        except Exception:
            logger.debug("LLM pre-load request failed (normal on first run)")

    # ── Main loop ───────────────────────────────────────────────────────
    def set_playback_active(self, active: bool) -> None:
        """Inform the LLM if TTS audio is currently playing."""
        self._playback_active = active

    async def _run(self) -> None:
        """Pull transcribed text → stream LLM response → push sentences."""
        while True:
            user_text: str = await self._in_q.get()

            # Drain stale transcripts — only process the LATEST
            while not self._in_q.empty():
                try:
                    newer = self._in_q.get_nowait()
                    logger.debug("Skipping stale LLM input: %s", user_text[:50])
                    user_text = newer
                except asyncio.QueueEmpty:
                    break

            logger.info("LLM input: %s", user_text)

            is_hard_interrupt = self._interrupt.is_set()

            if is_hard_interrupt:
                self._session_context["barge_ins_detected"] += 1

            # Soft interrupt filter (backchanneling)
            # If the user speaks during playback but didn't trigger a hard barge-in,
            # we just log it as a backchannel and keep playing/generating.
            if self._playback_active and not is_hard_interrupt:
                logger.info("Soft interrupt (backchanneling): %s", user_text)
                self._session_context["recent_soft_interrupts"] += 1
                self._history.append(ChatMessage(role="user", content=f"(User murmured: {user_text})"))
                if self._memory:
                    self._memory.save_message("user", f"(User murmured: {user_text})")
                continue

            # Cancel any in-flight generation for hard interrupts or normal turns
            if self._current_generation and not self._current_generation.done():
                self._current_generation.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await self._current_generation

            self._session_context["conversation_turn"] += 1
            logger.info("LLM input: %s", user_text)

            # Clear interrupt from previous turn
            self._interrupt.clear()

            # Add user message to history and persist
            self._history.append(ChatMessage(role="user", content=user_text))
            if self._memory:
                self._memory.save_message("user", user_text)
            self._trim_history()

            # Stream the response
            self._current_generation = asyncio.create_task(self._generate_response())
            try:
                await self._current_generation
            except asyncio.CancelledError:
                logger.info("LLM generation cancelled (barge-in)")
            finally:
                self._current_generation = None

            # Signal end of response with sentinel
            await self._out_q.put("")

    async def _generate_response(self) -> None:
        """Stream tokens from Ollama, split into sentences, push to TTS."""
        from utils.sentence_splitter import SentenceSplitter

        if self._client is None:
            logger.error("LLM client not started")
            return

        messages = self._build_messages()
        payload = {
            "model": self._cfg.model,
            "messages": messages,
            "stream": True,
            "keep_alive": "10m",
            "options": {
                "temperature": self._cfg.temperature,
                "num_predict": self._cfg.max_tokens,
                "top_p": self._cfg.top_p,
            },
        }

        url = self._cfg.endpoint
        splitter = SentenceSplitter()
        full_response: list[str] = []
        t0 = time.perf_counter()
        first_token = True

        try:
            async with self._client.stream("POST", url, json=payload) as response:
                response.raise_for_status()

                async for line in response.aiter_lines():
                    # Check for barge-in
                    if self._interrupt.is_set():
                        logger.info("LLM interrupted by barge-in")
                        break

                    if not line.strip():
                        continue

                    with contextlib.suppress(json.JSONDecodeError):
                        data = json.loads(line)
                        message = data.get("message", {})
                        token = message.get("content", "")
                        done = data.get("done", False)

                        if token:
                            if first_token:
                                ttft = (time.perf_counter() - t0) * 1000
                                logger.info("LLM TTFT: %.0fms", ttft)
                                first_token = False

                            full_response.append(token)

                            for sentence in splitter.feed(token):
                                text = self._clean_for_tts(sentence.strip())
                                if text:
                                    logger.debug("LLM sentence: %s", text)
                                    await self._out_q.put(text)
                                    if self._on_sentence_cb:
                                        self._on_sentence_cb(text)

                        if done:
                            break

            # Handle the end of the stream (either normal end, or interrupted)
            if self._interrupt.is_set():
                # We were hard-interrupted. Save exactly what the model managed to generate
                # before we killed the generation, so it has context on what it said.
                partial_text = "".join(full_response).strip()
                if partial_text:
                    self._history.append(
                        ChatMessage(
                            role="assistant",
                            content=f"{partial_text}- [Interrupted by user]"
                        )
                    )
                return

            # Normal completion
            remaining = splitter.flush()
            if remaining and remaining.strip():
                text = self._clean_for_tts(remaining.strip())
                if text:
                    await self._out_q.put(text)
                    if self._on_sentence_cb:
                        self._on_sentence_cb(text)

            assistant_text = "".join(full_response).strip()
            if assistant_text:
                self._history.append(
                    ChatMessage(role="assistant", content=assistant_text)
                )
                if self._memory:
                    self._memory.save_message("assistant", assistant_text)
                self._trim_history()

            elapsed = (time.perf_counter() - t0) * 1000
            logger.info("LLM response complete: %.0fms", elapsed)

        except httpx.HTTPError as exc:
            logger.error("Ollama connection error: %s", exc)
        except Exception:
            logger.exception("Unexpected LLM error")

    def _load_memory(self) -> None:
        """Load history from SQLite into current session."""
        if not self._memory:
            return

        # Load last N messages from persistent store
        history_rows = self._memory.load_history(self._cfg.context_window)
        for role, content in history_rows:
            self._history.append(ChatMessage(role=role, content=content))

        if self._history:
            logger.info("Loaded %d messages from session memory", len(self._history))

    # ── Response cleaning ──────────────────────────────────────────────
    @staticmethod
    def _clean_for_tts(text: str) -> str:
        """Normalize LLM output for spoken TTS delivery."""
        from utils.text_normalizer import normalize_for_tts

        return normalize_for_tts(text)

    # ── History management ──────────────────────────────────────────────
    def _build_messages(self) -> list[dict[str, str]]:
        """Build the messages array for the Ollama API call dynamically."""
        # Inject real-time context so the AI knows when it is
        now = datetime.now()
        time_str = now.strftime("%I:%M %p")  # e.g. "08:33 PM"
        date_str = now.strftime("%A, %B %d, %Y")  # e.g. "Tuesday, February 25, 2026"

        context_info = {
            **self._session_context,
            "current_time": time_str,
            "current_date": date_str,
        }
        context_str = json.dumps(context_info)

        dynamic_system_prompt = (
            f"{self._cfg.system_prompt}\n"
            f"[Current context: {context_str}]"
        )

        msgs: list[dict[str, str]] = [
            {"role": "system", "content": dynamic_system_prompt}
        ]
        for msg in self._history:
            msgs.append(msg.to_dict())
        return msgs

    def _trim_history(self) -> None:
        """Keep only the last N turns (user + assistant pairs)."""
        max_messages = self._cfg.context_window * 2
        if len(self._history) > max_messages:
            self._history = self._history[-max_messages:]
