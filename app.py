import os
import json
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from dotenv import load_dotenv
from openai import OpenAI

# Setup

load_dotenv()

app = FastAPI(title="Empathy Engine")
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

AUDIO_DIR = Path("static/audio")
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

app.mount("/static", StaticFiles(directory="static"), name="static")


# Emotion → Voice Parameter Mapping
#
# Three core emotions, each with:
#   tts_voice : which OpenAI voice to use
#   base_speed: speaking rate at "medium" intensity (1.0 = normal)
#
# Intensity scaling:
#   The detected intensity (low / medium / high) shifts the base speed
#   further in the same direction, so strong emotions sound more extreme.
#   e.g. "This is good" (low positive) → 1.20x (unchanged from base)
#        "This is the BEST DAY EVER!" (high positive) → 1.35x

EMOTION_PROFILES = {
    "positive": {
        "tts_voice": "nova",      # bright, warm voice
        "base_speed": 1.20,       # upbeat = slightly faster
        "description": "Upbeat and energetic",
        "color": "#4DFFC3",
        "icon": "😄",
    },
    "neutral": {
        "tts_voice": "alloy",     # balanced, clear voice
        "base_speed": 1.00,       # normal pace
        "description": "Balanced and informational",
        "color": "#6B7280",
        "icon": "😐",
    },
    "negative": {
        "tts_voice": "echo",      # subdued, deeper voice
        "base_speed": 0.85,       # slower = heavier, frustrated feel
        "description": "Subdued or tense",
        "color": "#FF4D6D",
        "icon": "😤",
    },
}

# How much to shift speed per intensity level
INTENSITY_DELTA = {
    "low":    0.00,   # no change from base
    "medium": 0.07,   # moderate shift
    "high":   0.15,   # strong shift
}


def compute_speed(emotion: str, intensity: str) -> float:
    """
    Apply intensity scaling on top of the base speed.
    - Positive emotions get faster as intensity rises.
    - Negative emotions get slower as intensity rises (heavier feel).
    - Neutral is unaffected by intensity.
    """
    profile = EMOTION_PROFILES[emotion]
    base  = profile["base_speed"]
    delta = INTENSITY_DELTA.get(intensity, 0.0)

    if base > 1.0:
        speed = base + delta       # positive: faster with intensity
    elif base < 1.0:
        speed = base - delta       # negative: slower with intensity
    else:
        speed = base               # neutral: unchanged

    return round(max(0.25, min(speed, 4.0)), 2)


# Emotion Detection via GPT-4o-mini

def detect_emotion(text: str) -> dict:
    """
    Classify text into positive / neutral / negative plus intensity.
    Returns a dict: { emotion, intensity, reasoning }
    """
    system_prompt = """You are an emotion classifier. Analyze the text and return ONLY a JSON object with these exact keys:
{
  "emotion": <one of: positive, neutral, negative>,
  "intensity": <one of: low, medium, high>,
  "reasoning": <one sentence explaining the classification>
}

Intensity guidelines:
- low:    mild emotional signal  (e.g. "That's nice")
- medium: clear emotional signal (e.g. "I'm really happy about this!")
- high:   strong unmistakable signal (e.g. "THIS IS THE BEST NEWS EVER!!!")

Return only the JSON. No markdown, no extra text."""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": text},
        ],
        temperature=0.2,
        max_tokens=120,
    )

    raw = response.choices[0].message.content.strip()
    # Strip accidental markdown fences
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    return json.loads(raw.strip())


# TTS via OpenAI

def synthesize_speech(text: str, voice: str, speed: float) -> str:
    """Generate audio with OpenAI TTS. Returns the saved filename."""
    filename = f"{uuid.uuid4().hex}.mp3"
    filepath = AUDIO_DIR / filename

    response = client.audio.speech.create(
        model="tts-1",
        voice=voice,
        input=text,
        speed=speed,
    )
    response.stream_to_file(str(filepath))
    return filename


# Request / Response Models (Pydantic)

class SynthesizeRequest(BaseModel):
    text: str

class SynthesizeResponse(BaseModel):
    audio_url: str
    emotion:   str
    intensity: str
    reasoning: str
    voice:     str
    speed:     float
    profile:   dict



# Routes


@app.get("/", response_class=HTMLResponse)
def index():
    """Serve the web UI, injecting emotion profiles for the frontend."""
    html = Path("templates/index.html").read_text(encoding="utf-8")
    html = html.replace("__EMOTION_PROFILES__", json.dumps(EMOTION_PROFILES))
    return HTMLResponse(content=html)


@app.post("/synthesize", response_model=SynthesizeResponse)
def synthesize(req: SynthesizeRequest):
    """
    Main endpoint — three steps:
      1. Detect emotion + intensity from input text  (GPT-4o-mini)
      2. Compute final TTS speed via intensity scaling
      3. Synthesize speech (OpenAI TTS) and return audio URL + metadata
    """
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="No text provided")

    try:
        # Step 1: classify
        result    = detect_emotion(text)
        emotion   = result.get("emotion", "neutral")
        intensity = result.get("intensity", "medium")
        reasoning = result.get("reasoning", "")

        if emotion not in EMOTION_PROFILES:
            emotion = "neutral"

        # Step 2: intensity scaling → final speed
        profile = EMOTION_PROFILES[emotion]
        voice   = profile["tts_voice"]
        speed   = compute_speed(emotion, intensity)

        # Step 3: generate audio
        filename = synthesize_speech(text, voice, speed)

        return SynthesizeResponse(
            audio_url=f"/static/audio/{filename}",
            emotion=emotion,
            intensity=intensity,
            reasoning=reasoning,
            voice=voice,
            speed=speed,
            profile={
                "description": profile["description"],
                "color":       profile["color"],
                "icon":        profile["icon"],
            },
        )

    except json.JSONDecodeError as e:
        raise HTTPException(status_code=500, detail=f"Emotion parsing failed: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Entry point

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
