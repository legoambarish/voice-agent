"""
Main Entry Point - AI Voice Agent

This is the main orchestration script that ties together all components
of the voice agent: wake word detection, audio recording, transcription,
RAG-based answer generation, and text-to-speech output.

Usage:
    1. Ensure all dependencies are installed: pip install -r requirements.txt
    2. Set up your .env file with required API keys
    3. Add your wake word .ppn file to the wakeword/ directory
    4. Run: python main.py
    
Flow:
    1. Wait for wake word ("Hey Tech" or your custom phrase)
    2. Record user's question (auto-stops on silence)
    3. Transcribe audio to text using Whisper
    4. Retrieve relevant context from Pinecone
    5. Generate answer using GPT-4
    6. Speak the answer using Edge TTS
    7. Repeat
"""

import time
import threading

from wakeword import wait_for_wake
from record import record_question
from translate import transcribe_audio
from answer import answer_question
from tts import speak


def speak_async(text: str) -> None:
    """
    Speak text in a background thread (non-blocking).
    
    Useful for playing transitional messages like "Processing..."
    while other work happens in the main thread.
    
    Args:
        text: Text to speak
    """
    threading.Thread(target=speak, args=(text,), daemon=True).start()


def main():
    """
    Main loop of the voice agent.
    
    Continuously listens for the wake word, then processes
    questions and speaks answers.
    """
    print("🧠 AI Voice Agent started")
    print("Waiting for wake word...")

    while True:
        # =========== 1. WAKE WORD DETECTION ===========
        wait_for_wake()
        print("🎙 Wake word detected")

        # Prompt user to ask their question
        speak("I'm listening. Please proceed with your question.")

        # =========== 2. RECORD QUESTION ===========
        record_question("question.wav")

        # Say "Processing" in background while we work (non-blocking)
        speak_async("Processing... Please wait")

        # =========== 3. TRANSCRIBE (SPEECH-TO-TEXT) ===========
        question = transcribe_audio("question.wav")
        print("📝 Question:", question)

        # Handle empty transcription
        if not question or not question.strip():
            print("⚠️ Empty transcription, skipping")
            continue

        # =========== 4. GENERATE ANSWER (RAG + GPT) ===========
        answer = answer_question(question)
        print("🤖 Answer:", answer)

        # Handle empty answer
        if not answer or not answer.strip():
            print("⚠️ Empty answer, skipping TTS")
            continue

        # =========== 5. SPEAK ANSWER (TEXT-TO-SPEECH) ===========
        speak(answer)

        # =========== 6. COOLDOWN ===========
        # Small pause before listening for next wake word
        time.sleep(1)


if __name__ == "__main__":
    main()
