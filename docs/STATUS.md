# Media Transcriber · Current scope

Transcribe local audio and video with optional machine-learning dependencies.

Check the optional ML dependencies for the intended backend. The executable pipeline does not provide speaker diarization.

## Validation boundaries

Start with the [source instructions](../README.md) and the [example or implementation](../requirements-ml.txt). Compare the observed result with the expected behavior before relying on it.

Review optional model downloads and their licenses before loading media. The base wheel and optional ML dependencies are separate.

Run `python scripts/check-public-source.py` with Python 3.10 or later for an offline link and inventory check. It does not install dependencies, start a service or validate application behavior.

## Roadmap and limits

The status labels below come from source or project notes. A TODO records an idea without a delivery date or commitment.

- **Unavailable** · The executable pipeline rejects speaker diarization. [Source](../src/media_transcriber/app.py)

## Test references

- [`tests/test_api.py`](../tests/test_api.py)
- [`tests/test_cli.py`](../tests/test_cli.py)
- [`tests/test_clockmap.py`](../tests/test_clockmap.py)

## Reporting results

Record the commit, operating system, tool versions, exact command and observed output. Distinguish source checks from interactive use, installation and release qualification. Mark checks that require unavailable inputs as unverified.
