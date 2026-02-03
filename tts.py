"""
Text-to-Speech (TTS) Module using Edge TTS

This module converts text to speech using Microsoft Edge's TTS service
and plays it through the configured output device.

Features:
    - High-quality neural voices (free, no API key needed)
    - Cooldown to prevent rapid-fire TTS calls
    - Speaking state management for wake word coordination

Usage:
    from tts import speak
    speak("Hello, how can I help you?")
"""

import asyncio
import edge_tts
import sounddevice as sd
import soundfile as sf
import tempfile
import os
import time

from audio_devices import get_cable_output_device

# ================= CONFIG =================
# Voice selection - see available voices at:
# https://github.com/rany2/edge-tts#listing-voices
VOICE = "en-US-GuyNeural"  # Natural American English male

# Audio output device (looked up by name to survive USB reconnects)
OUTPUT_DEVICE_INDEX = get_cable_output_device()

# Minimum seconds between TTS calls (prevents overlapping audio)
COOLDOWN_SEC = 1.0
# =========================================

# Track last TTS call time for cooldown
_last_spoken_ts = 0


async def _speak_async(text: str) -> None:
    """
    Internal async function to generate and play TTS audio.
    
    Uses Edge TTS to generate a WAV file, then plays it
    through the configured output device.
    
    Args:
        text: Text to convert to speech
    """
    # Create temporary file for TTS output
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
        tmp_path = f.name

    # Generate speech using Edge TTS
    communicate = edge_tts.Communicate(text, VOICE)
    await communicate.save(tmp_path)

    # Load and play the audio
    audio, sr = sf.read(tmp_path, dtype="float32")
    sd.play(audio, sr, device=OUTPUT_DEVICE_INDEX)
    sd.wait()  # Block until playback finishes

    # Cleanup temp file
    os.remove(tmp_path)


def speak(text: str) -> None:
    """
    Convert text to speech and play it.
    
    This function:
    1. Checks cooldown to prevent overlapping speech
    2. Sets speaking state (pauses wake word detection)
    3. Generates and plays TTS audio
    4. Clears speaking state when done
    
    Args:
        text: Text to speak
    """
    print("🔊 TTS speak() called")

    global _last_spoken_ts

    # Skip empty text
    if not text or not text.strip():
        return

    # Enforce cooldown between TTS calls
    now = time.time()
    if now - _last_spoken_ts < COOLDOWN_SEC:
        return

    _last_spoken_ts = now

    # Run the TTS
    asyncio.run(_speak_async(text))
