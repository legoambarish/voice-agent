"""
Audio Device Discovery Utilities

This module provides functions to find audio devices by name rather than
hardcoded indices. This makes the code portable across different machines
and survives USB device reconnections.

Usage:
    from audio_devices import get_cable_input_device, get_cable_output_device
    mic_idx = get_cable_input_device()
    speaker_idx = get_cable_output_device()
"""

import sounddevice as sd


def find_device_by_name(name_substring: str, kind: str = "input") -> int:
    """
    Find an audio device by partial name match.
    
    Searches all available audio devices for one containing
    the given substring in its name.
    
    Args:
        name_substring: Part of the device name to search for (case-insensitive)
        kind: "input" for microphones/capture, "output" for speakers/playback
    
    Returns:
        Device index (int)
    
    Raises:
        RuntimeError: If no matching device is found
    """
    devices = sd.query_devices()
    
    for i, device in enumerate(devices):
        if name_substring.lower() in device["name"].lower():
            if kind == "input" and device["max_input_channels"] > 0:
                return i
            if kind == "output" and device["max_output_channels"] > 0:
                return i
    
    # If not found, list available devices to help debugging
    print(f"\n❌ Device containing '{name_substring}' ({kind}) not found.")
    print("\nAvailable devices:")
    for i, device in enumerate(devices):
        direction = []
        if device["max_input_channels"] > 0:
            direction.append("input")
        if device["max_output_channels"] > 0:
            direction.append("output")
        print(f"  [{i}] {device['name']} ({', '.join(direction)})")
    
    raise RuntimeError(f"Audio device containing '{name_substring}' ({kind}) not found")


# ================= DEVICE CONFIGURATION =================
# Adjust these strings to match your audio device names
# Run this script directly to see available devices
MIC_NAME = "Microphone"   # System microphone for capturing audio (input)
SPEAKER_NAME = "Speakers"  # System speakers for TTS playback (output)
# ========================================================


def get_cable_input_device() -> int:
    """Get the microphone device index (for capturing audio)."""
    return find_device_by_name(MIC_NAME, kind="input")


def get_cable_output_device() -> int:
    """Get the speakers device index (for TTS playback)."""
    return find_device_by_name(SPEAKER_NAME, kind="output")


# ================= DEVICE SCANNER =================
if __name__ == "__main__":
    """Run this script to discover available audio devices."""
    print("🔍 Scanning audio devices...\n")
    
    try:
        input_idx = get_cable_input_device()
        print(f"✅ Input device (microphone): device index {input_idx}")
    except RuntimeError as e:
        print(f"❌ {e}")
    
    try:
        output_idx = get_cable_output_device()
        print(f"✅ Output device (speakers): device index {output_idx}")
    except RuntimeError as e:
        print(f"❌ {e}")
