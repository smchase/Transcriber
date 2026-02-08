# Transcriber

Record audio from your mic and transcribe it with Groq Whisper.

## Setup

```
uv sync
```

Add your Groq API key to `.env`:

```
GROQ_API_KEY=your_key_here
```

## Usage

```
uv run transcribe
```

Press Enter to stop recording. The audio and transcript are saved to `recordings/`.
