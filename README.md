# AI Voice Agent

A real-time AI voice assistant that listens for a wake word, records questions, and responds using RAG (Retrieval Augmented Generation) with GPT-4 and Text-to-Speech.

## Features

- 🎤 **Wake Word Detection** - Uses Picovoice Porcupine for custom wake word recognition
- 🗣️ **Speech-to-Text** - Transcribes audio using Faster Whisper (optimized for CPU)
- 🧠 **RAG-Powered Answers** - Retrieves relevant context from Pinecone and generates answers with GPT-4
- 🔊 **Text-to-Speech** - Natural voice output using Microsoft Edge TTS (free, no API key required)
- 🔇 **Voice Activity Detection** - Automatically stops recording when you stop speaking

## Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Wake Word │ ──▶ │   Record    │ ──▶ │  Transcribe │
│  Detection  │     │   Audio     │     │  (Whisper)  │
└─────────────┘     └─────────────┘     └─────────────┘
                                               │
                                               ▼
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│     TTS     │ ◀── │   GPT-4     │ ◀── │  Pinecone   │
│   (Speak)   │     │   Answer    │     │  Retrieve   │
└─────────────┘     └─────────────┘     └─────────────┘
```

## Prerequisites

- Python 3.10+
- Windows (tested on Windows 10/11)
- Microphone and speakers

## Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/voice-agent.git
   cd voice-agent
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up environment variables**
   ```bash
   cp .env.example .env
   ```
   Edit `.env` with your API keys:
   - `OPENAI_API_KEY` - Get from [OpenAI Platform](https://platform.openai.com/api-keys)
   - `PINECONE_API_KEY` - Get from [Pinecone Console](https://app.pinecone.io/)
   - `PORCUPINE_ACCESS_KEY` - Get from [Picovoice Console](https://console.picovoice.ai/)

4. **Set up wake word**
   - Train a custom wake word at [Picovoice Console](https://console.picovoice.ai/)
   - Download the `.ppn` file for Windows
   - Place it in the `wakeword/` directory
   - Update the path in `wakeword.py` if needed

5. **Ingest your knowledge base**
   - Add your content to `data/sources.txt` (use `===` as section delimiters)
   - Run: `python ingest.py`

## Usage

```bash
python main.py
```

1. Say your wake word (e.g., "Hey Tech")
2. Ask your question when prompted
3. Wait for the AI to respond
4. Repeat!

## Project Structure

```
voice-agent/
├── main.py           # Main entry point and orchestration
├── wakeword.py       # Wake word detection (Porcupine)
├── record.py         # Audio recording with VAD
├── translate.py      # Speech-to-text (Whisper)
├── retrieve.py       # Semantic search (Pinecone)
├── answer.py         # Answer generation (GPT-4)
├── tts.py            # Text-to-speech (Edge TTS)
├── audio_devices.py  # Audio device discovery
├── state.py          # Shared state management
├── ingest.py         # Knowledge base ingestion
├── data/             # Knowledge base files
│   └── sources.txt   # Your knowledge base content
├── wakeword/         # Wake word model files
│   └── *.ppn         # Your custom wake word model
├── .env.example      # Environment variables template
├── .gitignore        # Git ignore rules
└── requirements.txt  # Python dependencies
```

## Configuration

### Audio Devices
Edit `audio_devices.py` to match your device names:
```python
MIC_NAME = "Microphone"   # Your microphone name
SPEAKER_NAME = "Speakers"  # Your speaker name
```

Run `python audio_devices.py` to list available devices.

### System Prompt
Customize the AI's personality in `answer.py` or `.env file `:
```python
SYSTEM_PROMPT = """Your custom system prompt here..."""
```

### TTS Voice
Change the voice in `tts.py`:
```python
VOICE = "en-US-GuyNeural"  # See edge-tts for available voices
```

## Troubleshooting

**"Device not found" error**
- Run `python audio_devices.py` to see available devices
- Update `MIC_NAME` and `SPEAKER_NAME` in `audio_devices.py`

**Wake word not detecting**
- Check that the `.ppn` file matches your OS (Windows)
- Ensure `PORCUPINE_ACCESS_KEY` is valid
- Try speaking louder or adjusting microphone settings

**Empty transcriptions**
- Speak closer to the microphone
- Adjust `SILENCE_THRESHOLD` in `record.py`

## License

MIT License
