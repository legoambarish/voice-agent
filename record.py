"""
Audio Recording Module

This module captures audio from the configured input device (microphone)
using Voice Activity Detection (VAD) to automatically stop recording
when the speaker finishes talking.

Features:
    - Automatic silence detection (stops recording after silence timeout)
    - Maximum recording duration limit (prevents infinite recordings)
    - Configurable audio parameters

Usage:
    from record import record_question
    record_question("output.wav")
"""

import sounddevice as sd
import soundfile as sf
import numpy as np
import time

from audio_devices import get_cable_input_device

# ================= CONFIG =================
# Audio capture settings
SAMPLE_RATE = 16000      # 16kHz - optimal for speech recognition
FRAME_SIZE = 1024        # Audio frame size in samples

# Recording limits
MAX_SECONDS = 20         # Maximum recording duration (safety limit)
SILENCE_TIMEOUT = 1.5    # Seconds of silence before stopping
SILENCE_THRESHOLD = 0.015  # RMS threshold for silence detection

# Audio device (looked up by name to survive USB reconnects)
CABLE_DEVICE_INDEX = get_cable_input_device()
# =========================================


def rms(frame: np.ndarray) -> float:
    """
    Calculate Root Mean Square (RMS) of an audio frame.
    
    RMS is a measure of audio volume/energy, useful for
    voice activity detection.
    
    Args:
        frame: Audio samples as numpy array
        
    Returns:
        RMS value (higher = louder audio)
    """
    return np.sqrt(np.mean(frame ** 2))


def record_question(filename: str = "question.wav") -> None:
    """
    Record audio from the configured input device until silence is detected.
    
    Uses Voice Activity Detection (VAD) to automatically stop recording
    when the speaker stops talking (silence threshold exceeded for timeout period).
    
    Args:
        filename: Output WAV file path (default: "question.wav")
    """
    print("🎙 Recording question (meeting audio)...")

    frames = []
    silence_start = None
    start_time = time.time()

    # Open audio input stream
    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=FRAME_SIZE,
        device=CABLE_DEVICE_INDEX
    ) as stream:

        while True:
            # Read audio frame
            frame, _ = stream.read(FRAME_SIZE)
            volume = rms(frame)
            frames.append(frame.copy())

            now = time.time()

            # Voice Activity Detection (VAD)
            if volume > SILENCE_THRESHOLD:
                # Sound detected - reset silence timer
                silence_start = None
            else:
                # Silence detected
                if silence_start is None:
                    silence_start = now
                elif now - silence_start > SILENCE_TIMEOUT:
                    # Silence timeout exceeded - stop recording
                    break

            # Safety limit - prevent infinite recordings
            if now - start_time > MAX_SECONDS:
                break

    # Combine all frames and save to file
    audio = np.concatenate(frames, axis=0)
    sf.write(filename, audio, SAMPLE_RATE)

    print(f"✅ Saved {filename}")
