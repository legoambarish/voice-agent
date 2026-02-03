"""
Speech-to-Text (STT) Module using Faster Whisper

This module transcribes audio files to text using the Faster Whisper
library (optimized Whisper implementation for CPU).

Features:
    - One-time model loading (avoids 3-8s latency per transcription)
    - CPU-optimized with INT8 quantization
    - Configurable model size

Usage:
    from translate import transcribe_audio
    text = transcribe_audio("question.wav")
"""

from faster_whisper import WhisperModel

# ================= CONFIG =================
# Model size options: "tiny", "base", "small", "medium", "large-v2"
# Larger = more accurate but slower
MODEL_SIZE = "small"
# =========================================

# Load model ONCE at module import (not per-question)
# This saves 3-8 seconds latency per transcription
print("🔄 Loading Whisper model (one-time)...")
_model = WhisperModel(
    MODEL_SIZE,
    device="cpu",           # Use CPU (set to "cuda" for GPU)
    compute_type="int8"     # INT8 quantization for faster CPU inference
)
print("✅ Whisper model loaded")


def transcribe_audio(path: str = "question.wav") -> str:
    """
    Transcribe an audio file to text.
    
    Uses the pre-loaded Whisper model for fast transcription.
    
    Args:
        path: Path to the audio file (WAV format)
        
    Returns:
        Transcribed text string
    """
    # Run transcription
    segments, info = _model.transcribe(path)

    # Combine all segments into a single text string
    text = " ".join(segment.text.strip() for segment in segments)
    return text.strip()


# ================= TEST MODE =================
if __name__ == "__main__":
    result = transcribe_audio()
    print("📝 Transcription:")
    print(result)
