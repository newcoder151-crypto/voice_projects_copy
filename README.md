# Offline Voice Projects

Speech tools that run entirely offline on a shared recognition pipeline (voice activity detection and Whisper, on GPU or CPU).

| Project | Command | Purpose |
|---|---|---|
| **Dial** | `./start.sh dial` | Recognises spoken "Dial 8783987359 Connect" / "Disconnect" and sends the matching UDP message. |
| **Transcribe** | `./start.sh transcribe` | Converts audio files or live audio to text, with timestamps and speaker labels. |
| **OC server** | `./start.sh server` | Answers the OC in the IRS format (section 22): OC request in, dialled number out. |

All hosts, ports, paths, models and limits are set in `config/settings.yaml`.

**Contents:** [Installation](#installation) · [Dial](#dial) · [Transcribe](#transcribe) · [OC server](#oc-server) · [Live audio input](#live-audio-input) · [Deployment](#deployment) · [Troubleshooting](#troubleshooting) · [Development](#development) · [Licences](#licences-and-credits)

---

## Installation

**Requirements:** Linux x86_64 and Python 3.11+ (3.12 recommended; 3.10 is enough for dial and the server). An NVIDIA GPU is optional.

### Online

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-gpu.txt            # CUDA 12 / cuDNN 9 libraries, if not installed system-wide
pip install -r requirements-diarization.txt    # speaker labels only (torch + pyannote.audio)
python scripts/download_models.py --hf-token <token>
python scripts/check_offline.py                # verifies packages and model files
```

The token is needed once, for the speaker model ([Speaker labels](#speaker-labels)). Without speaker labels, set `diarization.enabled: false` and omit it.

### Offline target (RHEL 8/9/10)

Build the bundle on any Linux x86_64 machine with internet, then install it on the target.

```bash
HF_TOKEN=<token> ./scripts/build_bundle.sh      # wheels, models, checksums -> bundle/
# copy the project folder (including bundle/) to the target, then:
./scripts/install_offline.sh                    # verifies checksums, creates .venv, installs offline
python scripts/check_offline.py
```

- Options in `config/bundle.conf`: `INCLUDE_GPU_LIBS`, and `INCLUDE_PYANNOTE=0` to leave out torch and pyannote (about 3 GB) when speaker labels are not needed.
- Install the NVIDIA driver on the host. Open each UDP port you use: `sudo firewall-cmd --permanent --add-port=<port>/udp && sudo firewall-cmd --reload`.
- With SELinux enforcing, keep the project under `/opt`.

`start.sh` activates `.venv`, enforces offline mode and runs `python -m voice`.

---

## Dial

Recognises a spoken command and sends a UDP message.

| Spoken | UDP message |
|---|---|
| `Dial 8783987359 Connect` | `018783987359` (opcode `01` and the number); digits are also sent individually (`dial.digits`) |
| `Dial 8783987359` | same message, after 3 s of silence |
| `Disconnect` | `02` |

1. Set the receiver: `dial.udp.host` and `dial.udp.port`.
2. Optional dry run: `dial.udp.dry_run: true` logs messages without sending them.
3. Start:

```bash
./start.sh dial live            # live audio (see Live audio input)
./start.sh dial file call.wav   # one file or a folder
./start.sh dial watch           # new files in dial.input_dir
```

Command words, opcodes and message layout: `dial.words`, `dial.opcodes`, `dial.udp.*`. Reject false dials with `dial.min_confidence` and `dial.number_pattern`.

---

## Transcribe

Writes one `.txt` (readable) and one `.json` (segments, times, confidence) per audio file to `data/transcribe/output`.

```bash
./start.sh transcribe file talk.mp3     # one file or a folder
./start.sh transcribe watch             # new files in data/transcribe/input
./start.sh transcribe live              # live audio -> live_<time>.txt and .jsonl
```

**Whisper model and language.** Transcription uses its own model, set in `transcribe.asr` (dial and the server keep `asr.model_path`). Use a multilingual model such as Whisper large; English-only models (names ending in `.en`) cannot transcribe Hindi or other languages.

```yaml
transcribe:
  language: null            # null = detect; or hi, en, ... (more reliable when known)
  asr:
    model_path: models/asr/faster-whisper-large-v3   # folder containing model.bin (an absolute path also works)
    compute_type: int8_float16                       # large: about 2.5 GB of GPU memory (float16: about 4 GB)
    beam_size: 1                                     # 1 = fast; 5 = a little more accurate, slower, more GPU memory
    batch_size: auto                                 # audio files: 30 s pieces decoded at once, sized from free GPU memory
    oom_fallback: [{ compute_type: int8 }, { device: cpu, compute_type: int8 }]   # tried in order if the GPU is too full
```

```bash
./start.sh transcribe file talk.m4a --language hi    # force the language for this run
```

**Device and speed.** The start-up line states where the model runs, and the progress bar shows its load:

```
ASR model ready: GPU 0 (NVIDIA T400 4GB, 4.0 GB), int8_float16, beam 1, batch auto
talk.m4a:  50%|███████████████████████████▌     | 463/926s [00:04<00:03], GPU 92% · 3.3/4.0 GB
```

On the CPU it reads `CPU (8 cores)` and `CPU 100%`. GPU figures come from `nvidia-smi`. To transcribe faster:

| Setting (`transcribe.asr`) | Effect |
|---|---|
| `batch_size` | Pieces of a file decoded at once on the GPU; the main speed-up. `auto` sizes it from the free GPU memory; a number fixes it; `0` is off. |
| `beam_size` | `1` (default) is fast; `5` is a little more accurate but about twice as slow and needs several times the GPU memory. |
| `model_name: turbo` | Whisper large-v3-turbo: several times faster than large-v3 with a small accuracy loss; compare on your audio. Set a new `model_path` folder and run `python scripts/download_models.py` once. |
| `language` (under `transcribe`) | Skips language detection. |

**Warm-up.** Before the first file the model is started on a few seconds of noise, and one batched pass of the real size runs, so a batch that does not fit the free GPU memory is found and lowered at that point, not in the middle of your file (`ASR warm-up done in 8.2 s`). Disable with `asr.warmup.enabled: false`.

Files of a minute or longer show a progress bar (`progress.*`).

### Speaker labels

For audio files, every line carries the speaker. Whisper provides the words and times; a speaker model provides who is talking; the two are merged word by word, so a sentence in which the speaker changes is split at that word. Speakers are numbered by first appearance, per file.

```
[00:00:01.200 --> 00:00:04.800] Speaker 1: Good morning, how can I help you?
[00:00:05.100 --> 00:00:07.300] Speaker 2: I want to report a problem on the line.
```

```bash
./start.sh transcribe file call.wav --speakers 2    # known number of speakers (most reliable)
./start.sh transcribe file meeting.mp3              # number detected automatically
./start.sh transcribe file call.wav --no-speakers   # plain transcript
```

Live transcription is not labelled. In the JSON, each segment has a `speaker` field and the document a `speakers` summary.

**One-time model setup** (machine with internet):

1. Create a free Hugging Face account and accept the conditions at <https://huggingface.co/pyannote/speaker-diarization-community-1>.
2. Create a read token at <https://huggingface.co/settings/tokens>.
3. Run `python scripts/download_models.py --hf-token <token>` (or set `HF_TOKEN`). The model (about 40 MB) is stored in `models/diarization/` and runs offline afterwards.

**Settings** (`diarization:` in `settings.yaml`):

| Setting | Description |
|---|---|
| `enabled` | Speaker labels for audio files. |
| `backend` | `pyannote` (default, most accurate, needs torch) or `sherpa` (small, CPU only, no torch). |
| `num_speakers` | `0` detects automatically; `N` fixes the count. |
| `min_speakers`, `max_speakers` | Limits for automatic detection (pyannote), e.g. `max_speakers: 5`. |
| `device` | `auto` (GPU if available), `cuda` or `cpu`. |
| `batch_size` | GPU memory use; lower it (4, 2) after an out-of-memory warning. |
| `parallel` | `false`: identify speakers after Whisper finishes (less GPU memory). `true`: simultaneously. |
| `threshold` | Sherpa backend, automatic mode: lower finds more speakers. |
| `merge_gap_seconds` | Consecutive lines of one speaker closer than this are joined; `0` keeps every segment. |

Telephone-quality (8 kHz) audio and overlapping speech are the hardest cases; specify `--speakers N` there.

---

### Noise cleanup (optional, off by default)

Audio can be cleaned before recognition, for files and for `transcribe live` (dial is not affected):

```bash
./start.sh transcribe file talk.m4a --denoise fft         # fft | highpass
./start.sh transcribe file talk.m4a --no-denoise
python scripts/clean_audio.py talk.m4a talk_clean.wav     # write the cleaned audio to listen to it
```

| Method | Effect |
|---|---|
| `highpass` | Removes rumble and mains hum below `audio_cleanup.highpass_hz` (engines, trains). |
| `fft` | `highpass` plus ffmpeg's spectral denoiser. `fft_noise_floor_db` sets the noise level to remove: higher (-30) removes much more, lower (-50) almost nothing. |

To switch it on permanently set `audio_cleanup.enabled: true`.

**Why it is off by default.** Whisper is trained on noisy recordings, and cleanup artefacts cost it more than the noise did. Measured with a real Whisper model on 4 speech clips (990 words) mixed with hiss, engine rumble with hum, and babble at 0, 5 and 10 dB:

| Cleanup | Word error rate (lower is better) |
|---|---|
| none | 31.0% |
| `highpass` | 31.7% |
| `fft`, light (`nf` -50) | 31.5% |
| `fft`, strong (`nr` 30, `nf` -35) | 34.3% |
| `fft`, strongest (`nr` 40, `nf` -30) | 43.5% |
| RNNoise neural models (4 variants, not included) | 34% to 44% (31% to 33% blended at 40%) |

This used a small English model and synthetic noise; large-v3 is more robust still. Your recordings may differ (for example one steady hum), so compare `--denoise` and `--no-denoise` on them before enabling it. What helps more with noisy audio: a large multilingual model, `--language hi` when the language is known, and `--speakers N` for conversations.

### Checking a transcript

```bash
python scripts/check_transcript.py talk.wav talk.txt        # or the .json; add --vad-threshold 0.35 to compare
```

It compares the transcript with its audio: how much of the speech the voice detector hears has text, lines whose times lie over silence, short fragments, and (for recordings with silences between transmissions) transmissions labelled with more than one speaker. Run it before and after changing a setting.

### Radio mode (push-to-talk recordings)

For recordings of a radio net, with silence between transmissions and one person talking in each. The standard mode treats such a recording as continuous speech, which drops sentences, gives lines times that lie over silence and changes speaker in the middle of a sentence. Radio mode uses the structure instead:

1. It finds every transmission (sound between silences) with exact start and end times.
2. It skips transmissions without speech (squelch tails and clicks, where Whisper invents text) and drops placeholder text such as `[INAUDIBLE]`.
3. It packs the rest into Whisper windows and gives every word back to the transmission it was spoken in, with the times of the recording.
4. It takes one voice fingerprint per transmission and clusters them, so a transmission has exactly one speaker. The number of voices is found by itself, or given with `--speakers N`.

```bash
python scripts/download_models.py --radio            # once: the voice model (about 40 MB, no token)
./start.sh transcribe file audio0.wav --radio --language en --speakers 4
python scripts/check_transcript.py audio0.wav audio0.txt
```

Recommended settings for radio recordings (`settings.yaml`):

```yaml
transcribe:
  mode: radio                    # or pass --radio
  language: en
  initial_prompt: "Radio traffic between Alpha, Tango, Lima and Sierra. DID, NID, L-band, C2 command, OWS, track, scenario, reset, roger, hostile, friendly."   # your callsigns and terms
  asr:
    beam_size: 5                 # radio mode decodes one window at a time, so accuracy costs little time
diarization:
  num_speakers: 4                # the number of distinct voices on the net, if known (0 = find it)
```

A recording with no silence between transmissions falls back to the standard mode (with a warning). Radio mode is for audio files, not live audio. It does not use the pyannote model. Settings for the transmission finder are under `transcribe.radio`.

## OC server

Implements the OC to AI-module dial interface (IRS section 22).

```
OC --request (id 120)--> control server (always on) --opens--> voice server (RTP from the OC)
OC <--response (id 121)-- recognised dial number or disconnect
```

1. Set `server.control.port`, `server.voice.port` and `server.response.oc_port`. Values marked `CONFIRM` in the file are assumptions to verify against the IRS.
2. Open the control and voice UDP ports in the firewall.
3. Start: `./start.sh server`.

Every log line is tagged `[OC <ip>]`. Message ids, field layouts and byte order are configured in the `protocol:` section.

---

## Live audio input

| `live.source` | Description | Settings |
|---|---|---|
| `rtp` (default) | Listens for RTP/UDP | `dial.rtp.port`, `transcribe.rtp.port`, `live.rtp.codecs` |
| `microphone` | Local sound card (needs the `portaudio` system library) | `live.microphone_device` |
| `stream` | RTSP, HTTP, HLS or UDP stream | `live.stream_url`, `live.stream_options` |

RTP payloads: G.711 (0, 8), G.722 (9), Opus (97), 16-bit PCM (96). AMR and G.729 are not supported.

Test with a recording:

```bash
python scripts/send_rtp.py call.wav --project dial
```

---

## Deployment

Example `/etc/systemd/system/voice-dial.service` (use `transcribe live` or `server` for the other projects):

```ini
[Unit]
Description=Voice dial
After=network-online.target

[Service]
User=voice
WorkingDirectory=/opt/voice-projects
ExecStart=/opt/voice-projects/start.sh dial live
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload && sudo systemctl enable --now voice-dial
```

---

## Troubleshooting

| Problem | Resolution |
|---|---|
| Dial responds slowly | Check the `LATENCY` block in the log for the slow stage. Lower `dial.live.min_silence_ms` or use a smaller model (`asr.model_name`). |
| Wrong numbers dialled | Raise `dial.min_confidence` and set `dial.number_pattern` (e.g. `^[0-9]{10}$`). |
| Speech not detected | Check the status line; if `vad` stays low, adjust the input level or `live.microphone_device`. |
| Noisy recording, poor text | Noise cleanup rarely helps Whisper (see Noise cleanup); try `--denoise highpass` for rumble, compare with `--no-denoise`, and use the large model with `--language`. |
| Wrong language or gibberish text | Use a multilingual model in `transcribe.asr.model_path` (not `*.en`) and pass `--language hi` (or set `transcribe.language`) when the language is known. |
| GPU out of memory, or a CUDA error after it | Handled automatically at load and while running: the batch is halved, the model reloaded, then lower precision, then the CPU; the log shows each step (`transcribe.asr.oom_fallback`; `asr.oom_fallback` for dial). Check what else holds GPU memory with `nvidia-smi`. |
| Transcription is slow | Check the start-up line: `CPU` means the GPU was too full (see `nvidia-smi`). On the GPU raise `transcribe.asr.batch_size`, set `beam_size: 1`, or use `model_name: turbo`. |
| Speaker model out of GPU memory | The run continues on the CPU (slow). Lower `diarization.batch_size` and keep `diarization.parallel: false`. |
| Too many speakers, or speakers merged | Use `--speakers N` or set `diarization.min_speakers` / `max_speakers`. |
| Model missing at start | Run `python scripts/download_models.py --hf-token <token>`, or copy `bundle/models` into `models/`. |
| `pyannote.audio is not installed` | `pip install -r requirements-diarization.txt`, or set `diarization.backend: sherpa`. |

Set `logging.level: DEBUG` for detailed diagnostics.

---

## Development

```bash
pip install -r requirements-dev.txt
python -m pytest -q tests
md5sum -c md5sums.txt          # verify copied files
```

```
config/settings.yaml   all settings              voice/dial/          dial project
voice/transcribe/      transcribe project        voice/server/        OC server
voice/diarize.py       speaker models            voice/protocol/      IRS message codec
voice/asr.py           Whisper wrapper           scripts/             download, bundle, install, checks, RTP sender
```

---

## Licences and credits

- Speaker model: [pyannote.audio](https://github.com/pyannote/pyannote-audio) `speaker-diarization-community-1`, licensed CC-BY-4.0. Credit the authors in derived documentation.
- Speech recognition: [faster-whisper](https://github.com/SYSTRAN/faster-whisper) and OpenAI Whisper; voice activity detection: Silero VAD; optional lightweight speaker models and streaming recognition: [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx).
- Review each component's licence before redistribution.
