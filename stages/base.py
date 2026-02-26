"""
base.py — Common types and interfaces for pipeline stages.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum, auto


class PipelineState(Enum):
    """Overall state of the voice conversion pipeline."""

    INITIALIZING = auto()
    WARMING_UP = auto()
    LISTENING = auto()
    PROCESSING = auto()
    SPEAKING = auto()
    INTERRUPTED = auto()
    SHUTTING_DOWN = auto()


class PipelineStage(ABC):
    """Abstract base class for all pipeline stages."""

    @abstractmethod
    async def start(self) -> None:
        """Initialize the stage and start background tasks."""
        pass

    @abstractmethod
    async def stop(self) -> None:
        """Gracefully stop the stage and clean up resources."""
        pass
