# Media Transcriber

**Application** · Source under review

Transcribe local audio and video with optional machine-learning dependencies.

[Current scope](docs/STATUS.md) · [Security](SECURITY.md) · [Contributing](CONTRIBUTING.md)

## Try a small example

Start with [`requirements-ml.txt`](requirements-ml.txt).

Inspect optional ML requirements before choosing a backend. Use a short consented recording, compare the text with a reference and remove the temporary media and transcript after review.

## Scope and data

Check the optional ML dependencies for the intended backend. The executable pipeline does not provide speaker diarization.

Use fictional inputs in a separate workspace. Keep credentials, personal data, exports and backups outside the checkout.

## Check the source

Use a dedicated Python environment that meets the [project requirements](pyproject.toml). Install the Python `build` frontend in that environment before building a wheel. Start in a clean checkout at the repository root.

```sh
python -m build --wheel
```

Review optional model downloads and their licenses before loading media. The base wheel and optional ML dependencies are separate.

These checks cover selected components. See [validation boundaries](docs/STATUS.md) before using the results to assess a release.

## License

[MIT](LICENSE) applies to the original project material. Third-party components retain their own terms.
