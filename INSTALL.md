# Install CUTTO Local Transcript

This guide installs v0.4.0 of the standalone transcriber with CLI v4.
Use this release with CUTTO 0.8.2 for macOS. CLI v3 hosts, including CUTTO 0.8.1
for Windows, need the [v0.3.0 installation guide](https://github.com/AlekseySh/cutto_local_transcript/blob/v0.3.0/INSTALL.md).
For CUTTO 0.7.1–0.7.3, use [v0.2.2](https://github.com/AlekseySh/cutto_local_transcript/blob/v0.2.2/INSTALL.md).

Use macOS 14 or later on Apple silicon, or Windows x64. The inference runtime
uses the CPU. Setup needs an internet connection and at least 5.3 GB for the
model files, plus space for the Python environment and temporary downloads.

## 1. Install tools

On macOS, in a native ARM64 terminal, install Git, uv and FFmpeg with
[Homebrew](https://brew.sh/).

```sh
brew install git uv ffmpeg
```

If Homebrew bottles are unavailable on macOS 14, install [MacPorts for Sonoma](https://www.macports.org/install.php)
and open a new terminal so `port` is on `PATH`. Install uv with its standalone
installer and use the source archive in step 2.

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
sudo port install ffmpeg
```

On Windows, in PowerShell with [WinGet](https://learn.microsoft.com/windows/package-manager/winget/),
install the tools and the [Microsoft C++ runtime](https://onnxruntime.ai/docs/install/#requirements)
used by ONNX Runtime.

```powershell
winget install --id Git.Git -e
winget install --id astral-sh.uv -e
winget install --id Gyan.FFmpeg -e
winget install --id Microsoft.VCRedist.2015+.x64 -e
```

Open a new terminal after installation. Verify `uv --version`, `ffmpeg -version`
and `ffprobe -version`. Check `git --version` if you plan to clone the source.
If you install FFmpeg separately, add the directory containing both executables
to `PATH`. See the
[uv install guide](https://docs.astral.sh/uv/getting-started/installation/) and
[FFmpeg downloads](https://ffmpeg.org/download.html) for alternative packages.

## 2. Install the released source

On macOS, download and extract the source archive from a directory where you
want to keep the installation.

```sh
curl -fL https://github.com/AlekseySh/cutto_local_transcript/archive/refs/tags/v0.4.0.zip \
  -o cutto-local-transcript-v0.4.0.zip
unzip cutto-local-transcript-v0.4.0.zip
cd cutto_local_transcript-0.4.0
```

On Windows, extract the [v0.4.0 source archive](https://github.com/AlekseySh/cutto_local_transcript/archive/refs/tags/v0.4.0.zip)
to a stable location and enter its root directory. On either platform, you
can also clone the release tag.

```sh
git clone --depth 1 --branch v0.4.0 https://github.com/AlekseySh/cutto_local_transcript.git cutto-local-transcript-v0.4.0
cd cutto-local-transcript-v0.4.0
```

From the source root, install the dependencies and check Python.

```sh
uv sync --locked --no-dev
uv run --locked --no-dev python -c "import platform; print(platform.python_version(), platform.machine())"
```

uv uses the repository's `.python-version` to select CPython 3.13, downloads it
if needed and installs the dependencies from `uv.lock` into `.venv`. Expect
`3.13.x arm64` on macOS or `3.13.x AMD64` on Windows.

## 3. Download and verify the models

The default bundle directory on either platform is
`~/.local/share/cutto-local-transcript/models/whisper-turbo-fp32-beam5-nemotron-v1`
under your home directory. Set `CUTTO_LOCAL_MODELS` before downloading if you
want a different directory. Point it at the bundle itself, the directory that
will contain `whisper/`, `alignment/` and `diarization/`. Keep the same
setting for verification and transcription.

```sh
export CUTTO_LOCAL_MODELS="$HOME/speech-models/whisper-turbo-fp32-beam5-nemotron-v1"
```

```powershell
$env:CUTTO_LOCAL_MODELS = Join-Path $HOME 'speech-models\whisper-turbo-fp32-beam5-nemotron-v1'
```

```sh
uv run --locked --no-dev cutto-transcribe download-models
uv run --locked --no-dev cutto-transcribe doctor
uv run --locked --no-dev cutto-transcribe info
```

Version 0.4.0 uses the [pinned Hugging Face revision](https://huggingface.co/Lexibender/cutto-local-speech/tree/28674f9c393a7655da3211494b40b89671654d23)
in the [model manifest](src/cutto_local_transcript/data/local-speech-manifest.json).
The downloader keeps files that already match the manifest and verifies the
size and SHA-256 of each download before replacing the corresponding file.
Run it again to continue after a failed download or repair missing or
corrupt files. `doctor` checks the complete bundle, the CPU runtime, both FFmpeg
tools and the packaged native alignment helper. `info` prints the module,
model and cache identities as JSON. The v0.4.0 release uses
[CLI protocol v4](https://github.com/AlekseySh/cutto_local_transcript/blob/v0.4.0/docs/transcription/README.md).
Every `transcribe` invocation requires `--language` with one of the codes
listed by `info`. The output marks intervals where decoding stopped early or a
word or phrase may have looped.

## 4. Run both installation samples

From the checkout root, download the [v0.4.0 test fixtures](https://github.com/AlekseySh/cutto_local_transcript/releases/download/v0.4.0/test_fixtures.zip)
into `.local/`.

On macOS:

```sh
mkdir -p .local
curl --fail --location --output .local/test_fixtures.zip \
  https://github.com/AlekseySh/cutto_local_transcript/releases/download/v0.4.0/test_fixtures.zip
```

On Windows:

```powershell
New-Item -ItemType Directory -Force .local | Out-Null
$fixtureUrl = 'https://github.com/AlekseySh/cutto_local_transcript/releases/download/v0.4.0/test_fixtures.zip'
Invoke-WebRequest -Uri $fixtureUrl -OutFile .local/test_fixtures.zip
```

Check the archive's SHA-256 in either shell.

```sh
uv run --locked --no-dev python -c "import hashlib; print(hashlib.sha256(open('.local/test_fixtures.zip', 'rb').read()).hexdigest())"
```

When it matches `41e180ec6fcf2b04bb7719473e2069dd0c957c925a3ba5bb26d9e0676caf02c1`,
extract the archive and run the test.

```sh
uv run --locked --no-dev python -m zipfile -e .local/test_fixtures.zip .local
uv run --locked --no-dev cutto-transcribe self-test --fixtures .local/test_fixtures
```

The test runs diagnostics and real offline transcription on the English and
Russian samples. It checks language, text against the included references,
timestamps and speaker labels. After setup, the installed CLI can run directly
offline at `.venv/bin/cutto-transcribe` on macOS and
`.venv\Scripts\cutto-transcribe.exe` on Windows.

## Repair or upgrade

- If `doctor` reports a model error, check `CUTTO_LOCAL_MODELS` and rerun
  `download-models` and `doctor`. If it reports an FFmpeg error, fix the tools
  on `PATH` and open a new shell. If it reports a runtime error, repeat the
  locked sync with `uv sync --locked --no-dev --reinstall` and check the Python
  architecture. On Windows, also check the x64 C++ runtime.
- For an upgrade, install the new release tag in a separate checkout. Use the
  same model directory if both source manifests match. For a different
  manifest, point `CUTTO_LOCAL_MODELS` at a new directory before downloading.
  Run `doctor`, `info` and the new release's `self-test` before using it.
  To roll back, use the previous checkout and its original model directory.
- When upgrading from CLI v3 to v4 for CUTTO 0.8.2 on macOS, reuse the verified
  v0.3.0 model bundle. Register the new `.venv/bin/cutto-transcribe` executable
  in CUTTO and restart MCP. CUTTO will rebuild older local transcripts as needed.
