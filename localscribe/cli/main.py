"""CLI entry point for LocalScribe."""
import argparse
import sys
import signal
from pathlib import Path

from rich.console import Console
from rich.table import Table

from core.config import load_config

console = Console()


def cmd_test_audio(config: dict):
    import subprocess
    from core.audio.capture import AudioCapture

    helper_path = config["audio"]["helper_path"]
    mic_name = config["audio"].get("mic_device", "default")

    table = Table(title="Available Microphone Devices")
    table.add_column("Index", style="cyan")
    table.add_column("Name", style="white")
    table.add_column("Channels", style="green")
    table.add_column("Sample Rate", style="yellow")

    for d in AudioCapture.list_mic_devices():
        marker = ""
        if mic_name != "default" and mic_name.lower() in d["name"].lower():
            marker = " [bold blue](Mic)[/bold blue]"
        table.add_row(
            str(d["index"]),
            d["name"] + marker,
            str(d["channels"]),
            f"{d['sample_rate']:.0f}",
        )
    console.print(table)

    if not AudioCapture.check_helper(helper_path):
        console.print(f"\n[red]✗ Swift helper not found: {helper_path}[/red]")
        console.print("[yellow]  Build it: bash audio_helper/build.sh[/yellow]")
        sys.exit(1)
    console.print(f"\n[green]✓ Swift helper found: {helper_path}[/green]")

    console.print("[bold]Capturing 3s of system audio via Swift helper...[/bold]")
    try:
        proc = subprocess.run(
            [helper_path, "--test"], capture_output=True, text=True, timeout=15,
        )
    except subprocess.TimeoutExpired:
        console.print("[red]✗ Helper timed out — check Screen Recording permission.[/red]")
        console.print("[yellow]  System Settings → Privacy & Security → Screen Recording[/yellow]")
        sys.exit(1)

    if proc.returncode != 0 or "RMS:" not in proc.stdout:
        console.print(f"[red]✗ Helper failed:[/red] {proc.stderr.strip()}")
        console.print("[yellow]  Grant Screen Recording permission to your terminal.[/yellow]")
        sys.exit(1)

    rms_line = next((l for l in proc.stdout.splitlines() if l.startswith("RMS:")), "RMS: ?")
    console.print(f"[cyan]{rms_line}[/cyan]  (system audio capture OK)")

    # Microphone capture test — speak now to verify mic permission + signal.
    import numpy as np
    import sounddevice as sd
    from core.audio.capture import find_mic_index

    mic_index = find_mic_index(mic_name)
    sr = config["audio"]["sample_rate"]
    console.print("\n[bold]Capturing 3s from mic — speak now...[/bold]")
    try:
        rec = sd.rec(int(3 * sr), samplerate=sr, channels=1, dtype="float32", device=mic_index)
        sd.wait()
    except Exception as e:
        console.print(f"[red]✗ Mic capture failed: {e}[/red]")
        console.print("[yellow]  Grant Microphone permission to your terminal, then retry.[/yellow]")
        sys.exit(1)

    mic_rms = float(np.sqrt(np.mean(rec.flatten() ** 2)))
    status = "signal detected" if mic_rms > 0.001 else "silence / very quiet — check mic permission"
    color = "cyan" if mic_rms > 0.001 else "yellow"
    console.print(f"[{color}]Mic RMS: {mic_rms:.4f}[/{color}]  ({status})")


def _pipeline_status(msg: str):
    """Render a pipeline status line. The pipeline is UI-agnostic; it tags lines with
    a leading marker (✓/✗/→) that we map back to colors here, else a bold header."""
    if msg.startswith("✓"):
        console.print(f"[green]{msg}[/green]")
    elif msg.startswith("✗"):
        console.print(f"[red]{msg}[/red]")
    elif msg.startswith("→"):
        console.print(f"[yellow]{msg}[/yellow]")
    else:
        console.print(f"[bold]{msg}[/bold]")


def _prompt_attendees():
    """Ask for attendee names right after the meeting (before the long transcription/
    diarization), so the count can set the expected number of speakers."""
    console.print("\n[bold]Meeting ended. Who attended?[/bold]")
    console.print("[dim]Enter attendee names comma-separated — used to set the expected "
                  "speaker count and to label speakers. Your own name isn't needed. "
                  "Press Enter to skip.[/dim]")
    try:
        raw = input("Attendees: ").strip()
    except (EOFError, KeyboardInterrupt):
        return None
    return [a.strip() for a in raw.split(",") if a.strip()] or None


def _finalize(result, config: dict, attendees=None, diarize=True, allow_cleanup=True, prompt=True):
    """Thin CLI wrapper over core.pipeline.process_meeting. Prints status lines and,
    when interactive, prompts for attendees mid-pipeline (same as before)."""
    from core.pipeline import MeetingInput, process_meeting

    on_request = _prompt_attendees if (prompt and sys.stdin.isatty()) else None
    job = MeetingInput(result=result, config=config, attendees=attendees,
                       diarize=diarize, allow_cleanup=allow_cleanup)
    return process_meeting(job, on_status=_pipeline_status, on_request_attendees=on_request)


def cmd_record(config: dict, attendees=None, no_diarize=False, no_prompt=False):
    from core.session import Session

    def on_status(msg: str):
        console.print(f"[yellow]→ {msg}[/yellow]")

    def on_error(err: Exception):
        console.print(f"[red]ERROR: {err}[/red]")

    session = Session(config=config, on_status=on_status, on_error=on_error)

    def _stop_handler(sig, frame):
        # Restore default SIGINT so a second Ctrl+C during the attendee prompt aborts cleanly.
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        console.print("\n[bold yellow]Stopping recording...[/bold yellow]")
        result = session.stop()
        _finalize(result, config, attendees=attendees, diarize=not no_diarize, prompt=not no_prompt)
        sys.exit(0)

    signal.signal(signal.SIGINT, _stop_handler)
    console.print("[bold green]Recording (system audio + mic). Press Ctrl+C to stop.[/bold green]")
    console.print("[dim]Transcription starts after you stop — recording itself is instant.[/dim]")
    session.start()

    signal.pause()


def cmd_file(config: dict, file_path: str, attendees=None, no_diarize=False, no_prompt=False):
    """Process an existing recording (skip live capture). Never deletes the input."""
    from core.pipeline import build_meeting_from_file

    path = Path(file_path).expanduser()
    if not path.is_file():
        console.print(f"[red]✗ File not found: {path}[/red]")
        sys.exit(1)

    result = build_meeting_from_file(path, config)
    _finalize(result, config, attendees=attendees, diarize=not no_diarize,
              allow_cleanup=False, prompt=not no_prompt)


def main():
    parser = argparse.ArgumentParser(prog="localscribe")
    parser.add_argument(
        "--test", action="store_true",
        help="Test audio capture (lists mics, captures 3s of system audio, prints RMS).",
    )
    parser.add_argument(
        "--file", help="Process an existing recording (WAV) instead of recording live.",
    )
    parser.add_argument(
        "--attendees", help='Comma-separated attendee names for speaker ID, e.g. "Hyunwoo,Yanning,Emad".',
    )
    parser.add_argument(
        "--no-diarize", action="store_true", help="Skip speaker diarization (reproduce prior behavior).",
    )
    parser.add_argument(
        "--me", help="Your own name (the recording owner / mic channel). Excluded from remote speaker IDs.",
    )
    parser.add_argument(
        "--no-prompt", action="store_true",
        help="Don't ask for attendee names after the meeting (skip interactive speaker ID).",
    )
    args = parser.parse_args()

    config = load_config(source="cli")
    attendees = [a.strip() for a in args.attendees.split(",") if a.strip()] if args.attendees else None
    if args.me:
        config.setdefault("diarization", {})["owner_name"] = args.me

    if args.test:
        cmd_test_audio(config)
    elif args.file:
        cmd_file(config, args.file, attendees, args.no_diarize, args.no_prompt)
    else:
        cmd_record(config, attendees, args.no_diarize, args.no_prompt)


if __name__ == "__main__":
    main()
