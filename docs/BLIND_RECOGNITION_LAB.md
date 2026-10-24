# Blind Recognition Laboratory

An integrated RhodopSIN research workspace for **experimental audio-to-visual encoding and blinded
recognition testing**. It asks whether features of recorded single-word speech, transformed into
visual modulation and embedded in neutral video, can be associated with the concealed word by an
observer more often than under matched control conditions.

The platform **tests** that hypothesis; it does not assume it. Every stimulus is verified physically,
every condition has controls, the answer key stays encrypted until responses are locked, and the analysis
plan is fixed before testing. The software is designed to produce reproducible evidence whether the
results support or contradict the hypothesis.

---

## 1. Roles and modes

| Role | Mode | Access |
|---|---|---|
| **Operator** | *Blind Recognition Lab* tab (Operator Mode) | Requires the experiment passphrase. Imports recordings, enters target words, configures and generates stimuli, locks the experiment, completes it, unblinds it and analyses it. |
| **Participant** | **Participant Mode**: a separate full-screen process (`python -m rhodopsin participant <dir>`) | No passphrase. Reads only `participant/schedule.json` (trial ids and stimulus files) and writes only the response log. Never shows audio, waveforms, file names, target words, conditions, the trial key or correctness. |
| **Independent reviewer** | Judging tool (`python -m rhodopsin judge <packet>`) | Sees anonymised responses with shuffled candidate words; no conditions, no trial order, no answer. |

Launching Participant Mode from the operator workspace first forgets the operator key in that window.

## 2. Workflow and state machine

```
draft ──generate & verify stimuli──► stimuli_ready ──lock──► locked ──first session──► testing
      ◄──any configuration change──                                                       │
                                                                     complete (lock responses)
                                                                                           ▼
                                             unblinded ◄──unblind (verify key commitment)── completed
```

1. **Recordings** (Operator Mode, tab 1): import two or more WAV/FLAC/MP3/M4A/OGG files. Enter the
   target word or concept for each, plus optional *related terms* (used for scoring and frozen at
   lock). Set the preparation options (silence trimming, normalisation, spectral-gate noise reduction),
   then *Process & extract features*. Audio is never played. Words are masked unless *Reveal target
   words* is ticked.
2. **Neutral background** (tab 2): choose the generator, parameters and seed. Inspect static frames
   along the timeline without playback.
3. **Encoding** (tab 3): one or more encoding profiles (methods A–E). *Compute preview* plots the
   per-frame visual signals for any recording (encoded, scrambled or non-speech) together with the
   fidelity table and the list of what was preserved, transformed, compressed or discarded.
4. **Design & stimuli** (tab 4): conditions, repetitions, trial cap, randomisation seed, ordering
   constraint, rest interval, session limit, breaks, preservation and safety, the stimulus encoding
   preset, **the analysis plan**, the scoring rules and the participant instructions.
   *Generate & verify stimuli* produces every stimulus through the RhodopSIN pipeline (with its
   mandatory verification), then runs the physical checks and the randomised trial list.
   *Leak check* scans everything outside the vault. **Lock** freezes it all.
5. **Testing** (Participant Mode): consent and photosensitivity screen, then for each trial a
   preparation screen, playback, the response form and a rest. Break and stop are always available.
   A session can be resumed with its session code.
6. **Testing & integrity** (tab 5): response counts per session (contents are hidden), the integrity
   check, *Complete experiment* (locks responses) and the archive export.
7. **Evaluation & results** (tab 6): *Unblind* (checks the answer key against its lock-time commitment),
   *Run analysis*, export a judging packet, open the judging tool, import judge ratings, and open the
   HTML report.

## 3. Experiment directory and protection

```
BRL-XXXXXXXXXX/                 random id; nothing descriptive anywhere in paths or files
  experiment.json              public manifest: state history, hashes, commitments (no secrets)
  protected/vault.json         KDF parameters + encrypted passphrase verifier
  protected/*.enc              encrypted items (see below)
  base/BASE-xxxxxx.mkv         neutral base video (silent, metadata stripped, bit-exact muxing)
  stimuli/Sxxxxxxxx.mkv        stimuli (silent, random ids, no descriptive metadata)
  participant/schedule.json    trial order: index, trial id, stimulus file
  responses/<session>.jsonl    hash-chained responses;  responses/LOCKED.json after completion
  operator/                    verification reports and masks; bundled into the vault and removed at lock
  results/                     only after unblinding; timestamped, never overwritten
  archive/                     exported archives
```

**Authenticated encryption.** Each item is encrypted with AES-256-GCM using a key derived from the operator
passphrase with scrypt (N = 2¹⁵, r = 8, p = 1, 16-byte random salt). It has a random 96-bit nonce, and its
associated data is `"<experiment id>|<item name>"`, which binds every item to its name and experiment.
Tampering with or swapping an item fails authentication.

Vault items: `meta` (private title), `recordings` (original names, words, related terms, hashes),
`audio_*` (original files), `prepared_*`, `features_*`, `design`, `stimuli` (stimulus → condition/target),
`intended_signals`, `encoded_targets`, `physical_checks`, `trials` (**answer key**), `seeds`,
`operator_bundle`, `events` (operator audit log), `judging_key_*` and `judge_results`.

**Commitments.** At lock the manifest records:
* the SHA-256 of the design (including the analysis plan and scoring rules);
* the hashes of the base video, every stimulus and the schedule;
* the SHA-256 of every encrypted item;
* a key commitment `SHA-256(answer key ‖ random nonce)`.

Unblinding verifies the key against this commitment, and the seeds are revealed in the manifest only after
completion.

**Responses.** The response log is append-only. Each record holds the hash of its predecessor and its own
SHA-256, so editing, deleting or reordering a record breaks the chain. Submitted responses cannot be changed
in the interface. *Complete* writes the chain heads to `LOCKED.json`, after which nothing can be appended.

**Never overwritten.** Results, answer keys, packets and archives get unique timestamped names.

**Leak check.** Target words, related terms and original file stems are searched in:
* every file name outside the vault;
* the contents of every non-media file;
* the container metadata (format, stream and chapter tags) of every media file.

Every stimulus is also checked for audio streams. Raw compressed media bytes are deliberately *not*
scanned: short words occur in them by chance.

## 4. Audio preparation and features (`rhodopsin/brl/audio.py`)

Decoding uses PyAV to mono 16 kHz. Preparation, in order: optional stationary noise reduction (spectral
gating against the quietest 10% of STFT frames); silence trimming at a threshold relative to peak, with
padding; then peak or RMS normalisation. All features use a 10 ms hop:

| Feature | Definition |
|---|---|
| waveform peak, RMS level | of the prepared signal |
| short-time energy | RMS in 25 ms Hann windows (linear and dB) |
| temporal envelope | \|Hilbert(x)\|, 30 Hz 4th-order Butterworth low-pass (zero-phase) |
| onset / offset | first/last frame within the activity threshold of the peak short-time RMS |
| F0 | normalised autocorrelation, 40 ms window, 60–400 Hz, voicing ≥ 0.45, parabolic refinement (tested: 180 Hz tone → error < 1 Hz) |
| spectrum | long-term average spectrum (Welch) |
| spectral centroid | per frame (NaN in silence); energy-weighted mean |
| multi-band envelopes | 4th-order Butterworth band-pass, Hilbert envelope, 30 Hz low-pass; log-spaced edges (default 100–7000 Hz) |
| spectrogram | 25 ms Hann STFT, 512-point, dB |
| spectral flux, onset strength | positive spectral difference; 10 Hz low-pass |
| modulation spectrum | amplitude spectrum of the mean-removed envelope |

## 5. Audio-to-visual encoding (`rhodopsin/brl/encoding.py`)

**Raw audio is never put into the video.** Its oscillations (tens of Hz to kHz) cannot be represented at
video frame rates. Every method maps *features* to per-frame unit signals that drive RhodopSIN `data`
oscillators, so the existing preservation, safety, export and verification engine applies unchanged.

For every channel:

1. **Transform** (in the word's own time base): smoothing, normalisation (min-max → 0..1, peak → −1..1,
   or z-score/3 clipped → −1..1), optional power, inversion and delay.
2. **Placement**: the word occurs `repetitions` times, starting after `lead_in_s` and separated by `gap_s`.
   With **fixed span** (default 2 s) every word is time-stretched to the same duration, so word length cannot
   act as an identity cue. Otherwise a fixed `time_stretch` is used. The signal is 0 outside the word windows.
3. **Anti-aliasing**: the signal is built at max(400 Hz, 8 × fps), low-passed at the cutoff (default
   0.2 × fps, never above 0.45 × fps; 4th-order Butterworth, zero-phase) and sampled at the exact output
   frame timestamps.
4. **Fidelity accounting**, per channel:
   * preserved energy fraction;
   * reconstruction correlation (between the high-rate signal and the interpolated frame samples);
   * 95% bandwidth in video time and source time;
   * a classification: preserved (≥ 0.9), compressed (0.5–0.9) or discarded (< 0.5).
5. **Amplitude** in the export = profile strength × channel weight, in target-component units.

| Method | Mapping |
|---|---|
| **A**: amplitude envelope | one feature (default envelope) → one target component and region |
| **B**: multi-band spectral | n band envelopes (joint or per-band normalisation) → separate colour channels, or spatial **horizontal stripes** (lowest band at the bottom), **vertical stripes** or **concentric rings** (lowest at centre) |
| **C**: spectrotemporal | log-spaced spectrogram bins (dB, 50 dB range) → the same spatial layouts. Optional hue/chroma from the spectral centroid (z-score). Optional texture-contrast channel: spectral flux modulates luma inside a fine pseudo-random texture mask. |
| **D**: composite | groups of weighted feature terms with individual delays (phase relationships), summed and peak-normalised per group |
| **E**: custom mapping | free rows: feature → transform (smoothing, normalisation, invert, power, delay, weight) → target component → region |

The report states explicitly what is lost: kHz waveform oscillations, F0 and formant frequencies as
oscillation frequencies, and source-time content above cutoff ÷ stretch. Preserving measurable
characteristics does not make the information recognisable to an observer; that is what the experiment
tests.

## 6. Neutral Visual Stimulus Generator (`rhodopsin/brl/background.py`)

The eight methods are smooth grayscale gradient, low-detail procedural texture, spatially filtered noise,
low-contrast abstract motion, slowly changing interference pattern, soft geometric lattice, static field,
and pseudo-random luminance texture.

All of them are built from smooth fields; none contains glyphs, objects or scenes. The noise-based methods
use seeded spectral synthesis (band-limited power-law spectrum with per-component phase drift and spatial
translation), which is periodic and exactly reproducible. Colour is composed in BT.709 Y′CbCr:

* Y′ = luminance + contrast·v
* Cb, Cr = saturation·(cos h, sin h)·(1 + spread·u)

The controls are: luminance, contrast, saturation, hue, colour spread, texture complexity, spatial frequency,
motion speed, temporal variation, seed, resolution, frame rate and duration.

The base video is encoded once per experiment as lossless 16-bit FFV1 with bit-exact muxing. The same
settings and seed give a byte-identical file (this is tested). **One base video is used for every
condition**, and its choice never depends on the targets.

Objective consistency checks:
* every stimulus's source is the same base (SHA-256 recorded);
* each stimulus's mean-luma shift relative to the base is reported;
* the unmodified control is pixel-identical to the base (tested).

No background can be guaranteed to be free of subjective associations. The generator only removes obvious
semantic content and keeps the background identical across conditions.

## 7. Conditions

| Condition | Stimulus |
|---|---|
| **A: Encoded** | the target recording's encoding (one stimulus per target and encoding profile) |
| **B: Unmodified control** | the base video exported through the identical pipeline with zero modulation (one shared stimulus). Each trial carries a *nominal* target that is never embedded. |
| **C: Scrambled** | each channel inside each word window replaced by an IAAFT surrogate (Schreiber & Schmitz 1996). This preserves the value distribution exactly and the amplitude spectrum approximately, while destroying temporal and cross-channel structure. Because short, smooth signals have few Fourier components, 50 seeded surrogates are drawn and the least correlated one is kept. Over 20 test words the worst-case own-word correlation was 0.025. Timing (word windows) is preserved by design. |
| **D: Matched non-speech** | noise shaped to the word's long-term spectrum, with the word's onset, offset and RMS level and a smooth plateau envelope (no syllables, pitch or formant transitions). It is encoded with the same profile, then each channel's mean and standard deviation in the word windows is matched to the encoded speech signal. |

Trials are balanced: each target appears `repetitions` times in each condition (once per encoding profile
in the encoded condition). The order is a seeded permutation, with seeded swap-repair to avoid the same
target in consecutive trials. Trial ids are random. All randomisation decisions and seeds are stored in the
vault and revealed after completion.

## 8. Mandatory signal verification

Every stimulus goes through RhodopSIN's verification system, which records the audio-feature signals, the
intended modulation (per oscillator and per probe), the limited and applied layers, and the decoded export.
It then recovers the modulation from the pixels and compares it with the intended signal. Sampled `data`
signals are evaluated with:

* gain and phase (template regression with Hilbert quadrature);
* **timing lag** (cross-correlation peak with sub-frame interpolation; tolerance ±0.5 frame);
* **spectral correlation** (log amplitude spectra within the band);
* mean coherence;
* the usual integrity, visual-preservation and flash-safety metrics.

Experiment-level physical checks decode every stimulus against the base and correlate the recovered layout
signals with *every* target's intended signal within the word windows:

* **specificity matrix**: encoded stimuli should match their own target, and controls should match none;
* **ideal-observer identification**: the fraction of encoded stimuli whose best-matching target is correct.
  This measures whether target information is *physically present in the video*, not whether anyone
  perceived it;
* **sham checks**: the unmodified control has exactly zero recovered modulation, and scrambled controls
  show no own-target correlation.

The optional external photodiode comparison from RhodopSIN's Analysis workspace provides the third
measurement layer (the physical display). Mathematical encoding, recovered video data and physical display
measurements are kept distinct.

## 9. Participant interface

The participant flow is:

1. **Consent and photosensitivity screen**: instructions, precautions, and a required consent checkbox.
2. Optional participant code (no real names), or a session code to resume.
3. For each trial: a neutral "Trial k of N" preparation screen with a user-controlled **Start video**.
4. Full-screen playback, with a pre-decoding thread and a timestamp-scheduled presenter; late frames are
   counted and recorded.
5. The response screen. It asks *"What words, images, concepts, memories, or impressions came to mind while
   watching the video?"* and offers:
   * a large free-text box;
   * **"Nothing specific came to mind."**;
   * primary impression, secondary associations and emotional impression;
   * confidence 0–100%;
   * whether the impression emerged during or after playback (or both, or not sure);
   * notes.
6. A rest countdown, then the next trial.

**Esc / STOP** halt playback at any time. *Take a break* and *Stop experiment* are on every screen between
videos. Scheduled breaks occur every N trials, and the session-time limit recommends ending the session.
Every response is timestamped and locked on submission. No list of target words is ever shown, and
correctness is never revealed.

## 10. Blind evaluation

**A. Independent blind evaluation.** The judging packet contains every valid response in a random order,
under new random item ids. Each item has k candidates: the true word plus k − 1 decoys, shuffled. The packet
contains no conditions, trial ids or order; the mapping stays in the vault. Reviewers rate every candidate
0–100 in the judging tool. Importing the ratings computes the rank of the true target (ties broken by a
seeded jitter), top-rank hits per condition against chance 1/k (exact binomial), and the mean rank against
(k + 1)/2.

**B. Automated similarity** (`rhodopsin/brl/scoring.py`, versioned `rhodopsin-text-scoring-1`). The fields
used (by default free text, primary and secondary) are normalised (NFKD, lower-case, alphanumeric tokens)
and scored on separate measures:

| Measure | Rule |
|---|---|
| exact | the normalised target (or multi-word phrase) occurs as a token sequence |
| stem | a response token shares a stem with a target token (documented suffix stemmer) |
| related | a prespecified related term (frozen at lock) occurs (exact or stem) |
| phonetic | Soundex equality with the target's main token (tokens ≥ 3 letters) |
| orthographic | character-trigram Jaccard ≥ threshold (default 0.6) |
| semantic | optional embedding cosine similarity (`sentence-transformers:<model>`) if installed; otherwise reported as unavailable |
| level | 3 exact/stem, 2 related, 1 phonetic/orthographic, 0 none |

Loose matches are never merged into exact recognition. "Nothing specific" scores 0. All rules, thresholds
and the version are part of the locked design hash.

## 11. Statistics (`rhodopsin/brl/analysis.py`, `stats.py`)

* **Valid response**: submitted (text, or "nothing specific") and playback watched to the end. Incomplete
  trials are reported, never imputed.
* **Descriptives per condition**: exact, stem, related, phonetic and orthographic rates with 95% Wilson
  intervals; mean level; the "nothing specific" rate; confidence distributions.
* **False-match rate**: every valid response is scored against every *non-target* word (mismatched pairs).
  **Control rate**: control trials scored against their nominal targets.
* **The one confirmatory test** is the one named in the analysis plan and fixed at lock. It is labelled
  *confirmatory* only if the current design hash equals the lock-time hash. The options are:
  * `encoded_vs_controls_permutation`: T = mean(encoded) − mean(controls), with condition labels permuted
    (Monte-Carlo, seeded, one-sided, p = (1 + #{T* ≥ T}) / (1 + B)), plus a bootstrap CI of the difference;
  * `target_permutation`: encoded trials scored against all targets, with true-target labels permuted
    across trials;
  * `judge_rank_binomial`: top-rank hits on encoded trials against 1/k (exact binomial).
* **Exploratory** (labelled as such and uncorrected): results by encoding profile and strength, by
  repetition and by trial block; order effects (Spearman of trial index against score, for encoded and
  controls separately); confidence against match; encoded minus each control with bootstrap CIs; the other
  permutation test; and judge summaries.
* **Sample size**: the minimum detectable difference at 80% power for the actual numbers of encoded and
  control trials.
* **Decision wording**: p < α is reported as "inconsistent with the null hypothesis of no target-specific
  information beyond the controls". p ≥ α is reported as "no evidence … This is not proof of absence". A
  result is never called successful because an impression can be associated with a target in hindsight.

The tests validate the analysis with two simulated participants. A *perfect perceiver* (writes the concealed
word on encoded trials only) gives confirmatory p < 0.01. A *null* responder (random target words) gives
p > 0.05, with a false-match rate near 1/3 for three targets.

## 12. Safety

* RhodopSIN's safety engine applies to every stimulus: the amplitude cap, frame-level brightness, contrast
  and saturation limits, minimum fades, and the WCAG-style flash analysis of the actual output.
  Hazardous configurations are blocked.
* The pre-export hazard prediction sums excursions **per pixel**, so regions add only where they overlap.
  Multi-band stripe encodings are judged by their real local excursion, while overlapping full-frame
  channels still accumulate.
* The anti-aliasing cutoff keeps every feature signal well below the frame-rate Nyquist frequency.
* Participant safety: the precautions and consent screen, Esc/STOP at all times, rest intervals, scheduled
  breaks and a session-time limit.
* Operators can inspect stimuli without repeated playback: static background frames, encoded-signal plots,
  verification tables, the specificity matrix, and the frame inspector and pixel trajectories in the
  Analysis workspace.
* Subtle or low-amplitude modulation is **not** assumed to be safe.

## 13. Validation tests (`tests/test_brl.py`)

All tests use synthetic recordings (`synth_word`: deterministic speech-like syllables with harmonic source,
formant resonators and consonant bursts) and artificial targets. No real participants are needed.

| Requirement | Test |
|---|---|
| Import of several one-word recordings (WAV, FLAC, MP3, M4A, OGG) | `test_audio_import_formats_and_feature_accuracy`, `test_operator_imports_several_recordings` |
| Recordings and targets not accessible or identifiable in Participant Mode | `test_participant_mode_cannot_access_secrets` |
| Correct feature extraction (F0, onset/offset, centroid, bands) | `test_audio_import_formats_and_feature_accuracy` |
| Deterministic feature-to-visual mappings (A–E) | `test_feature_to_visual_mapping_is_deterministic` |
| Reproducible backgrounds (frames and byte-identical base file) | `test_neutral_backgrounds_reproducible` |
| All conditions share one base video | `test_all_conditions_share_the_same_base` |
| No audio streams, no metadata leaks | `test_exported_videos_silent_and_metadata_clean` |
| Randomisation reproducible from its seed, balanced, no consecutive repeats | `test_randomization_reproducible_and_balanced` |
| Responses hidden from the key until completion; locked; tamper-evident | `test_responses_locked_tamper_evident_and_key_hidden` |
| Vault items authenticated | `test_vault_items_are_authenticated` |
| Encoded signals survive export (verified, gain ±2%, lag < 0.25 frame, ideal observer 100%) | `test_encoded_signals_survive_export` |
| Sham controls free of target modulation | `test_sham_controls_free_of_target_modulation` |
| Analysis detects a real effect and not a null effect | `test_analysis_detects_real_effect_and_not_null` |
| Reproducible results; judging round trip | `test_results_reproducible_and_judging_roundtrip` |
| Archive sufficient for independent review | `test_archive_sufficient_for_independent_review` |
| Scoring separates exact from loose matches | `test_scoring_rules_separate_exact_from_loose` |
| Statistics primitives; design validation; GUI | `test_statistics_primitives`, `test_design_validation_catches_problems`, `test_operator_and_participant_gui` |

## 14. Limitations

* **What can be encoded.** At video frame rates only slowly varying features survive: envelope, band
  levels, centroid and pitch *values*, at roughly 6–27 Hz feature bandwidth. Phonetic fine structure cannot
  be represented. The experiment therefore tests whether these coarse feature trajectories carry
  recognisable information, not whether "speech" is embedded.
* **Semantic similarity** needs the optional `sentence-transformers` package and a model, neither of which is
  bundled. Without them only lexical, related-term, phonetic and orthographic measures are computed. The
  stemmer is a simple English suffix stripper.
* **Physical display.** Verification measures pixels in the file. Display refresh, gamma, PWM backlights
  and participant viewing conditions are not controlled; the optional photodiode import measures them.
  Playback timing is scheduled from PTS on a Qt timer, and late frames are recorded per trial.
* **Blinding scope.** Participant Mode exposes no identifying information. However, someone with file-system
  access could, for example, notice that the unmodified control is identical to the base video, or that
  repeated trials reuse a stimulus file. Run Participant Mode on a machine or account where participants
  cannot browse the experiment directory. Before lock, operator verification reports are stored in plain
  form (without words) in `operator/`; they are encrypted at lock.
* **Order.** One trial order per experiment is shared by all sessions. For several participants with
  independent orders, create separate experiments (or analyse sessions as repeated measures with the shared
  order recorded).
* **Key handling.** A lost passphrase makes the vault unrecoverable. *Lock (forget passphrase)* drops the
  key reference, but Python cannot guarantee that memory is wiped.
* **Non-speech control.** It is synthetic (LTAS-shaped noise with matched timing and level); operator-supplied
  non-speech recordings are not supported.
* **Neutral backgrounds.** No visual background can be guaranteed free of subjective associations.
