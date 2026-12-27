from .demo import DemoEngine
from .faster_whisper import FasterWhisperEngine
from .whisper_cli import WhisperCliEngine


def engine_registry():
    engines = [DemoEngine(), FasterWhisperEngine(), WhisperCliEngine()]
    return {engine.name: engine for engine in engines}


__all__ = ["engine_registry", "DemoEngine", "FasterWhisperEngine", "WhisperCliEngine"]
