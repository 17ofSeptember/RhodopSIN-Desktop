# RhodopSIN-Desktop: team workspace

This is the working guide for collaborators in the private [RhodopSIN-Desktop repository](https://github.com/17ofSeptember/RhodopSIN-Desktop) and the [RhodopSIN GitHub Project](https://github.com/users/17ofSeptember/projects/1).

## Purpose and scope

Coordinate desktop application development, cross-platform validation, spectral verification, photosensitivity safeguards, user experience, and reproducible research. The repository is private. **No open-source license has been selected; all rights are reserved by the author.** Repository access does not grant permission to republish the source or redistribute research media.

For implementation and test details, read [README.md](../README.md), [technical documentation](TECHNICAL_DOCUMENTATION.md), and [Blind Recognition Lab documentation](BLIND_RECOGNITION_LAB.md).

## Suggested Project board configuration

The GitHub Project is a planning board; GitHub Issues and pull requests in this repository are the implementation records. Configure the Project at the link above, then add the repository's issues to it.

**Status columns**

1. **Backlog**: ideas or findings not yet specified.
2. **Ready**: acceptance criteria and scope confirmed; available to claim.
3. **In progress**: assigned contributor is actively working.
4. **In review**: pull request open; review, tests, and safety checks pending.
5. **Done**: merged, verified, and documented.

**Suggested fields**

- **Priority**: P0 critical/safety, P1 high, P2 normal, P3 optional.
- **Area**: Core & signal processing; Safety; Verification; Desktop GUI; Windows; Linux; Blind Recognition Lab; Tests/CI; Documentation.
- **Platform**: Cross-platform, Windows, Linux.
- **Owner**: use the GitHub issue assignee, not an informal name in a note.
- **Target**: optional date or iteration once the team agrees on milestones.

Suggested views: **Board** grouped by Status; **Backlog** table sorted by Priority; **My work** filtered by assignee; **Safety & verification** filtered by Area. These settings are recommendations, not automatically configured.

## How work moves

1. Create an issue with the relevant template. Define the problem, reproducible evidence, and acceptance criteria. Do not include secrets, raw participant data, or real-world photosensitive stimuli.
2. Triage the issue. Set priority and area on the Project, assign one owner, and move it to Ready.
3. Create a descriptive feature branch, ideally `issue-<number>-short-description`. Do not commit directly to `main` for feature work.
4. Make focused changes with corresponding tests. Use synthetic clips and mock data wherever possible.
5. Open a pull request referencing the issue (for example, `Closes #12`). Explain changes, tests, risks, and safety implications.
6. Request another collaborator to review changes. Verify Windows/Linux impact, FFmpeg behavior, and the safety path as applicable.
7. Merge only when checks pass and review feedback is addressed. Move the Project item to Done. Update documentation for user-visible behavior.

## Definition of done

- Acceptance criteria demonstrated, not merely asserted.
- Relevant `python -m pytest` checks pass, or an explicit reason is recorded for any unavailable test.
- For GUI work, exercise an appropriate platform and the offscreen path where relevant.
- For signal, export, or verification work, compare **intended**, **applied**, and **recovered** results using synthetic inputs.
- For photosensitivity-related code, demonstrate that conservative defaults and hazardous-export blocking remain operational; never relax safety restrictions just to get a test to pass.
- No secrets, experimental participant information, unconsented content, or large generated media committed.
- Documentation is updated where behavior or installation changes.

## Working agreements

- Use Issues to discuss scope, and pull requests for code review. Avoid duplicate threads in multiple chats.
- Keep PRs small and reversible. Do not force-push shared branches or rewrite `main`.
- Flag uncertain scientific interpretations as hypotheses. Frequency-range preset names do not imply neurological efficacy or medical benefits.
- Do not run visual exposure experiments on collaborators or participants without informed consent and an appropriate safety protocol. Prefer offline measurements and synthetic outputs.
- Report security, blinding, and participant-data weaknesses privately to the repository owner; do not paste secrets or identifying data into issues.

## First-time collaborators

1. Obtain an explicit invite to the **private repository** and access to the **GitHub Project**. These permissions are separate.
2. Review [CONTRIBUTING.md](../CONTRIBUTING.md) and [README.md](../README.md).
3. Install dependencies for your system, run the tests, and note platform-specific limitations.
4. Select one Ready issue, request assignment, and make a small pull request.
