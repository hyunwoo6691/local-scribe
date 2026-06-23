# LocalScribe (CLI)

A **local** meeting recorder for macOS. It records your meeting (system audio + your mic),
transcribes it on-device with Whisper, summarizes it with Claude, and writes a clean
Markdown note into your Obsidian vault. Audio never leaves your machine — only the
transcript text is sent to Claude for the summary.

- 🎙️ Records **system audio** (what you hear) **and your microphone** together
- 📝 On-device transcription (Apple-Silicon GPU via MLX Whisper) — no audio uploaded
- 🧠 AI summary (Claude by default; local Ollama or OpenAI optional)
- 🗂️ Output as an **Obsidian Markdown** note + raw transcript
- 👥 Speaker labels out of the box (**Me** / **Remote**); full multi-speaker diarization optional

---

## Requirements

| | |
|---|---|
| **Mac** | Apple Silicon (M1/M2/M3/M4). Intel Macs are **not** supported. |
| **macOS** | 13 (Ventura) or newer (needs ScreenCaptureKit). |
| **Python** | 3.11+ (3.13 recommended). Install via [Homebrew](https://brew.sh): `brew install python@3.13` |
| **Xcode Command Line Tools** | For building the audio helper: `xcode-select --install` |
| **Disk** | ~3 GB for dependencies + ~1.5 GB for the Whisper model (downloaded on first run). |
| **Claude API key** | Required for AI summaries — get one at <https://console.anthropic.com>. Pay-as-you-go; the default haiku model is very cheap. |

---

## Install

```bash
# 1. Get the code
git clone <YOUR_REPO_URL> localscribe
cd localscribe

# 2. Create the virtual environment (the name must be exactly "localscribe-env")
python3 -m venv localscribe-env

# 3. Install dependencies
./localscribe-env/bin/pip install -U pip
./localscribe-env/bin/pip install -r requirements.txt

# 4. Add your Claude API key (create a .env file in the project root)
echo 'ANTHROPIC_API_KEY=sk-ant-...' > .env
```

> The first `./run.sh` automatically builds the Swift audio helper (needs Xcode Command
> Line Tools) and downloads the Whisper model. The first run is slow; later runs are fast.

---

## Permissions (one-time)

LocalScribe runs inside your terminal, so macOS grants permission to **your terminal app**
(Terminal.app or iTerm2), not to LocalScribe. Grant both:

1. **Screen Recording** — System Settings → Privacy & Security → **Screen Recording** → enable your terminal app. *(This is how system audio is captured.)*
2. **Microphone** — System Settings → Privacy & Security → **Microphone** → enable your terminal app.

You'll be prompted the first time you record. After granting, **quit and reopen your terminal**.

---

## Usage

```bash
./run.sh            # start recording — press Ctrl+C to stop and process
./run.sh --test     # 3-second audio check (prints a system-audio level — verifies permission)
```

When you stop (Ctrl+C), LocalScribe transcribes, summarizes, and saves the note. It will
ask for attendee names (used to label speakers) — just press Enter to skip.

**Other commands:**

```bash
# Re-process an existing recording instead of recording live
./run.sh --file recordings/2026-06-23_10-00_meeting.wav

# Provide attendees up front (skips the prompt)
./run.sh --attendees "Alice,Bob,Carol"

# Set your own name (your mic channel is labeled with it)
./run.sh --me "Alice"

# Skip speaker diarization (faster; default speaker labels are Me / Remote)
./run.sh --no-diarize
```

---

## Output

After a meeting you get, inside your Obsidian vault (`~/obsidian/LocalScribe/meetings/` by default):

- `YYYY-MM-DD_HH-MM_<title>.md` — the summarized meeting note (action items, decisions, summary)
- `..._transcript.txt` — the full raw transcript
- The raw `.wav` is kept in `recordings/` (set `keep_recording: false` in `config.yaml` to auto-delete)

If the Claude key is missing or the summary fails, the **transcript is still saved** — you never lose the recording.

---

## Configure

Settings live in `config.yaml` (already filled in with sensible defaults). The fields you'll
most likely want to change:

```yaml
obsidian:
  vault_path: ~/obsidian/                 # ← point this at YOUR Obsidian vault
  meetings_dir: LocalScribe/meetings/   # subfolder for notes

diarization:
  owner_name: "Hyunwoo"                   # ← change to YOUR name (labels your mic channel)

transcription:
  model: mlx-community/whisper-large-v3-turbo   # turbo = fast; large-v3 = slightly more accurate
  initial_prompt: "Domain terms: ..."     # ← replace with your own jargon, or clear it.
                                           #    Biases transcription toward terms you say a lot.

summarization:
  provider: claude                        # claude | ollama | openai
  claude:
    model: claude-haiku-4-5-20251001      # cheap + fast; swap to a Sonnet model for important meetings
```

**Summary style:** on first run a `summary_rules.md` is created next to your notes
(`~/obsidian/LocalScribe/summary_rules.md`). Edit it to change the summary format,
add a glossary, or correct recurring names/terms.

---

## Optional features

### Speaker diarization (separate multiple remote speakers)
By default speakers are labeled by channel (**Me** = your mic, **Remote** = everyone on system audio).
To separate multiple remote people by name, you need a free Hugging Face token **with the gated
pyannote models accepted**:

1. Create a token at <https://huggingface.co/settings/tokens>
2. Accept the model terms for: `pyannote/speaker-diarization-3.1`, `pyannote/segmentation-3.0`, `pyannote/speaker-diarization-community-1`
3. Add it to `.env`: `HUGGINGFACE_TOKEN=hf_...`
4. Run with attendees: `./run.sh --attendees "Alice,Bob"`

(Without a token, diarization is silently skipped and you get the Me/Remote labels — no error.)

### Free local summaries with Ollama (no Claude key / no cost)
1. Install [Ollama](https://ollama.com), then `ollama pull llama3.1:8b`
2. Make sure it's running (`ollama serve` or the Ollama app)
3. Set `summarization.provider: ollama` in `config.yaml`

### Notion output
Set `output.targets: [obsidian, notion]`, add a Notion database/page ID under `output.notion`,
and put `NOTION_TOKEN=...` in `.env`.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| "Recording is essentially silent" / no audio | Grant **Screen Recording** + **Microphone** to your terminal, then **reopen the terminal**. Run `./run.sh --test`. |
| Mic captures nothing (clamshell / lid closed) | The built-in mic is disabled with the lid closed. Use AirPods or a USB mic and set it as the default input in System Settings → Sound. |
| Diagnose audio devices | `./localscribe-env/bin/python diag_audio.py` |
| First run is very slow | It's downloading the ~1.5 GB Whisper model. One time only. |
| No summary, only a transcript | Check `ANTHROPIC_API_KEY` in `.env`, or switch to Ollama (see above). |
| Helper build fails | Install Xcode Command Line Tools: `xcode-select --install` |

---

## How it works

Recording is **stereo**: the left channel is system audio (labeled **Remote**), the right is
your mic (labeled **Me**). At stop, each channel is transcribed separately and merged in time
order — this handles people talking over each other and gives you-vs-remote attribution for free.
The merged transcript goes to Claude with your `summary_rules.md` to produce the note.

Everything runs locally except the final summarization request (transcript text only).

---

## Privacy

- Audio is recorded and transcribed **on your Mac**; recordings never leave it.
- Only the **transcript text** is sent to Claude (or OpenAI) to generate the summary.
- Use the **Ollama** provider for a fully offline, no-cost summary.
