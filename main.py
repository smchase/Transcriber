#!/usr/bin/env python3
"""Simple CLI audio recorder with Groq Whisper transcription."""

import sys
import threading
from datetime import datetime
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

SAMPLE_RATE = 16000
OUTPUT_DIR = Path(__file__).parent / "recordings"


def record_audio() -> np.ndarray:
    """Record audio until Enter is pressed."""
    print("Recording... Press Enter to stop.")

    chunks = []
    recording = True

    def callback(indata, frames, time, status):
        if status:
            print(f"Recording status: {status}", file=sys.stderr)
        if recording:
            chunks.append(indata.copy())

    def wait_for_enter():
        nonlocal recording
        input()
        recording = False

    threading.Thread(target=wait_for_enter, daemon=True).start()

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, callback=callback):
        while recording:
            sd.sleep(100)

    return np.concatenate(chunks) if chunks else np.array([])


def transcribe(audio_path: Path) -> str:
    """Send audio to Groq Whisper and return transcript."""
    print("Transcribing...")
    with open(audio_path, "rb") as f:
        return Groq().audio.transcriptions.create(
            file=(audio_path.name, f.read()),
            model="whisper-large-v3-turbo",
        ).text


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    wav_path = OUTPUT_DIR / f"{timestamp}.wav"

    # Record
    audio = record_audio()
    if len(audio) == 0:
        print("No audio recorded.")
        sys.exit(1)

    print(f"Recorded {len(audio) / SAMPLE_RATE:.1f} seconds")

    # Save
    sf.write(wav_path, audio, SAMPLE_RATE)
    print(f"Saved: {wav_path}")

    # Transcribe
    try:
        transcript = transcribe(wav_path)
    except Exception as e:
        print(f"Transcription failed: {e}")
        sys.exit(1)

    # Save transcript
    txt_path = wav_path.with_suffix(".txt")
    txt_path.write_text(transcript)
    print(f"Saved: {txt_path}")

    print("\n--- Transcript ---")
    print(transcript)


if __name__ == "__main__":
    main()
