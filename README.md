# The Empathy Engine

A simple project that converts text into speech that tries to match the emotion behind it.

Instead of reading text in a flat tone, this system detects whether the text is positive, neutral, or negative, and adjusts how it sounds when spoken.

## What it does

- Takes input text
- Detects its emotion (positive / neutral / negative)
- Estimates how strong the emotion is (low / medium / high)
- Adjusts voice + speaking speed
- Returns a generated .mp3 file

## Features

- Emotion detection using GPT-4o-mini
- Intensity scaling (stronger emotions → bigger effect on speed)
- Different voice + speed for each emotion
- Simple web UI to test inputs
- FastAPI backend with API docs at `/docs`

## Setup & Running

### 1. Clone the repo

```bash
git clone https://github.com/YOUR_USERNAME/empathy-engine.git
cd empathy-engine
```

### 2. Create virtual environment

```bash
python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add OpenAI API key

```bash
cp .env.example .env
```

Then edit `.env`:

```
OPENAI_API_KEY=your_api_key_here
```

### 5. Run the app

```bash
python app.py
```

Open:

- http://localhost:8000
- http://localhost:8000/docs

## How it works

### Step 1 — Emotion Detection

The input text is analyzed to determine:

- emotion → positive / neutral / negative
- intensity → low / medium / high

I used GPT-4o-mini here because it handles context better than simple sentiment libraries.

### Step 2 — Emotion → Voice Mapping

Each emotion is mapped to:

- a voice
- a base speaking speed

| Emotion  | Voice | Base Speed |
| -------- | ----- | ---------- |
| positive | nova  | 1.20×      |
| neutral  | alloy | 1.00×      |
| negative | echo  | 0.85×      |

I kept only 3 emotion classes to keep things simple and predictable.

### Step 3 — Intensity Scaling

The intensity adjusts the speed further:

- Positive → faster with higher intensity
- Negative → slower with higher intensity
- Neutral → stays the same

Example:

- "This is good" → slightly fast
- "THIS IS AMAZING!!!" → much faster

### Step 4 — Audio Generation

The final voice + speed is passed to a TTS model (`tts-1`), which generates an `.mp3` file.

## Project Structure

```
empathy-engine/
├── app.py
├── requirements.txt
├── .env.example
├── templates/
│   └── index.html
└── static/
    └── audio/
```

## API

### POST /synthesize

**Request**

```json
{ "text": "I just got promoted!" }
```

**Response**

```json
{
  "audio_url": "/static/audio/<id>.mp3",
  "emotion": "positive",
  "intensity": "high",
  "voice": "nova",
  "speed": 1.35
}
```

## Notes / Design Choices

- Used GPT for better understanding of context
- Kept mapping rule-based so it’s easy to control and explain
- Focused on speed instead of pitch since it’s more consistent across TTS systems

## Limitations

- Depends on API for emotion detection and audio
- Emotion detection may not always be perfect
- Only speed is adjusted (no pitch control)

## Future Improvements

- Replace GPT with a smaller model for faster inference
- Add more emotions (e.g. surprise, fear)
- Add pitch / pause control

## Requirements

- Python 3.9+
- OpenAI API key
