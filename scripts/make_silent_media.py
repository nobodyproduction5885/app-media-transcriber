from __future__ import annotations

import argparse
import math
import struct
import wave
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a tiny non-speech WAV for import testing")
    parser.add_argument("output", type=Path, nargs="?", default=Path("sample-tone.wav"))
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--rate", type=int, default=16_000)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(args.output), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(args.rate)
        frames = bytearray()
        for index in range(int(args.seconds * args.rate)):
            envelope = min(1.0, index / (args.rate * .1), (args.seconds * args.rate - index) / (args.rate * .1))
            value = int(4000 * max(0, envelope) * math.sin(2 * math.pi * 440 * index / args.rate))
            frames.extend(struct.pack("<h", value))
        stream.writeframes(frames)
    print(args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
