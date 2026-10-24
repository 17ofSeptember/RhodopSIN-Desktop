# Contributing to RhodopSIN-Desktop

RhodopSIN-Desktop is a **private research repository**. Participation is by invitation. No license has been selected, and all rights are reserved by the author. Keep project code, research artifacts, and any participant information within the explicitly authorized collaboration.

## Start here

- Read [README.md](README.md), [technical documentation](docs/TECHNICAL_DOCUMENTATION.md), and [team workflow](docs/TEAM_WORKFLOW.md).
- Use the [team GitHub Project](https://github.com/users/17ofSeptember/projects/1) for planning and repository Issues for work definitions.
- For a first contribution, choose a focused issue with clear acceptance criteria.

## Development environment

Prerequisites: Python 3.11+, FFmpeg and ffprobe. Use the platform-specific setup steps in the README (`install_windows.bat`, `install_linux.sh`, or `install_linux_mint.sh`).

To install for development:

```bash
python -m venv .venv
# Activate the virtual environment for your OS, then:
python -m pip install -e ".[dev]"
python -m pytest
```

On a headless Linux test environment, use `QT_QPA_PLATFORM=offscreen python -m pytest`. GPU/NVENC tests may skip if supported hardware is absent. Never report a skipped test as a pass on GPU hardware.

## Branches, issues, and pull requests

1. Open or claim an Issue before substantial work.
2. Branch from an up-to-date `main`, with a name such as `issue-23-fix-vfr-probe`.
3. Keep changes specific to the issue. Add focused regression tests.
4. Open a PR against `main` with `Closes #<issue-number>`, a concise summary, commands executed, and any platform/safety risks.
5. Request review before merging. Prefer squash merges for self-contained changes; coordinate on shared branches.

Do not commit generated videos, experimental vaults, participant data, API keys, credentials, or local machine paths. Check `.gitignore` before adding new output formats.

## Validation expectations

- Signal changes: use synthetic deterministic inputs; verify expected sampling, aliasing, channel crosstalk, and intended/applied/recovered signals.
- Encoder changes: test lossless and lossy paths relevant to the change; record FFmpeg and frame-rate behavior.
- GUI changes: check Windows and/or Linux as appropriate, plus offscreen smoke tests.
- Blind Recognition Lab changes: preserve blinding, access boundaries, consent, preregistration/locked analysis and data integrity.
- Safety changes: preserve conservative defaults and blocking of hazardous exports. A test must never require direct viewing of hazardous flicker.
- Documentation: update examples and user-facing help for behavior changes.

## Responsible collaboration

The product is an engineering research instrument, not a medical device. Preset frequency names are frequency labels, not proof of physiological effects. Do not make efficacy claims unsupported by measurements. Never display flicker stimuli to others without consent and appropriate precautions.

Privately notify the repository owner about vulnerabilities involving safety interlocks, encryption, blinding or participant privacy. Avoid detailed public reproduction instructions until the owner has assessed the issue.
