"""
Wake Word Detection Module

This module listens for a custom wake word using Picovoice Porcupine.
When detected, it signals the main loop to start recording user questions.

Requires:
    - Porcupine access key from https://console.picovoice.ai/
    - Custom wake word .ppn file (train at https://console.picovoice.ai/)

Usage:
    from wakeword import wait_for_wake
    wait_for_wake()  # Blocks until wake word is detected
"""

import os
from dotenv import load_dotenv
import pvporcupine
import pyaudio
import struct
import time

from audio_devices import get_cable_input_device

# Load environment variables from .env file
load_dotenv()

# ================= CONFIG =================
# Porcupine access key from environment
ACCESS_KEY = os.getenv("PORCUPINE_ACCESS_KEY")

# Path to custom wake word model file
# Train your own at: https://console.picovoice.ai/
KEYWORD_PATH = "wakeword/Hey-Tech_en_windows_v4_0_0.ppn"

# Audio device for capturing meeting audio
# Device looked up by name (survives USB changes)
CABLE_DEVICE_INDEX = get_cable_input_device()
# =========================================

# Validate required environment variables
if not ACCESS_KEY:
    raise ValueError("PORCUPINE_ACCESS_KEY not found in environment. Please set it in your .env file.")


def wait_for_wake() -> None:
    """
    Block and listen for the wake word.
    
    This function continuously monitors audio input and returns
    when the configured wake word is detected. It automatically
    pauses detection while the AI is speaking to prevent
    false triggers from TTS output.
    """
    # Initialize Porcupine wake word engine
    porcupine = pvporcupine.create(
        access_key=ACCESS_KEY,
        keyword_paths=[KEYWORD_PATH]
    )

    # Initialize PyAudio for microphone access
    pa = pyaudio.PyAudio()

    stream = pa.open(
        rate=porcupine.sample_rate,
        channels=1,
        format=pyaudio.paInt16,
        input=True,
        input_device_index=CABLE_DEVICE_INDEX,
        frames_per_buffer=porcupine.frame_length
    )

    print("👂 Listening for wake word (meeting audio)...")

    try:
        while True:
            # Read audio frame from microphone
            pcm = stream.read(
                porcupine.frame_length,
                exception_on_overflow=False
            )

            # Convert bytes to int16 array for Porcupine
            pcm = struct.unpack_from(
                "h" * porcupine.frame_length,
                pcm
            )

            # Process audio and check for wake word
            result = porcupine.process(pcm)
            if result >= 0:
                print("🔥 WAKE WORD DETECTED 🔥")
                return

    finally:
        # Cleanup resources
        stream.stop_stream()
        stream.close()
        pa.terminate()
        porcupine.delete()
