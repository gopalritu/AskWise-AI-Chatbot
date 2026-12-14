
import os
import io
import requests

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request, send_file
from groq import Groq

load_dotenv()

app = Flask(__name__)

API_KEY = os.getenv("GROQ_API_KEY")
TEXT_MODEL = os.getenv("GROQ_TEXT_MODEL", "openai/gpt-oss-20b")
VISION_MODEL = os.getenv("GROQ_VISION_MODEL", "qwen/qwen3.8-27b")

STT_MODEL = os.getenv("GROQ_STT_MODEL", "whisper-large-v3-turbo")
TTS_MODEL = os.getenv("GROQ_TTS_MODEL", "canopylabs/orpheus-v1-english")
TTS_VOICE = os.getenv("GROQ_TTS_VOICE", "troy")

client = Groq(api_key=API_KEY) if API_KEY else None

SYSTEM_PROMPT = """
You are AskWise, a multilingual AI assistant.

Your name is AskWise.
You are developed by Ritu Raj, a fourth-year B.Tech Computer Science student.

Reply in the same language as the user.
Understand English, Hindi and Hinglish.
Give complete, accurate and useful answers.
Use simple language and clear formatting.
Never invent personal information or achievements.
"""

@app.route("/")
def home():
    return render_template("index.html")


# EXISTING TEXT AND IMAGE CHAT API
@app.route("/ask", methods=["POST"])
def ask():
    if client is None:
        return jsonify({"error": "GROQ_API_KEY is missing."}), 500

    data = request.get_json(silent=True) or {}

    question = str(data.get("question", "")).strip()
    history = data.get("history", [])
    image_data = data.get("image")

    if not question:
        return jsonify({"error": "Please enter a question."}), 400

    if len(question) > 4000:
        return jsonify({"error": "Question is too long."}), 400

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    if isinstance(history, list):
        for item in history[-8:]:
            if not isinstance(item, dict):
                continue

            role = item.get("role")
            text = str(item.get("text", "")).strip()

            if role == "model":
                role = "assistant"

            if role in ("user", "assistant") and text:
                messages.append({
                    "role": role,
                    "content": text[:4000]
                })

    if image_data:
        if not isinstance(image_data, str) or not image_data.startswith("data:image/"):
            return jsonify({"error": "Invalid image."}), 400

        if len(image_data) > 7_000_000:
            return jsonify({"error": "Image is too large."}), 400

        messages.append({
            "role": "user",
            "content": [
                {"type": "text", "text": question},
                {
                    "type": "image_url",
                    "image_url": {"url": image_data}
                }
            ]
        })

        model = VISION_MODEL

    else:
        messages.append({"role": "user", "content": question})
        model = TEXT_MODEL

    try:
        result = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.3,
            max_completion_tokens=350
        )

        answer = result.choices[0].message.content or ""
        return jsonify({"answer": answer})

    except Exception as error:
        print("Groq chat error:", error)
        return jsonify({"error": "AI service error."}), 502


# ESP32 MICROPHONE -> GROQ WHISPER -> TEXT
@app.route("/audio/transcribe", methods=["POST"])
def audio_transcribe():
    if not API_KEY:
        return jsonify({"error": "GROQ_API_KEY is missing."}), 500

    audio = request.files.get("audio")

    if audio is None:
        return jsonify({
            "error": "Audio file missing. Use multipart field named audio."
        }), 400

    raw = audio.read()

    if not raw:
        return jsonify({"error": "Audio is empty."}), 400

    if len(raw) > 20 * 1024 * 1024:
        return jsonify({"error": "Audio exceeds 20 MB."}), 400

    try:
        response = requests.post(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            headers={
                "Authorization": f"Bearer {API_KEY}"
            },
            files={
                "file": (
                    audio.filename or "recording.wav",
                    raw,
                    audio.mimetype or "audio/wav"
                )
            },
            data={
                "model": STT_MODEL,
                "response_format": "json"
            },
            timeout=90
        )

        if not response.ok:
            print("Groq STT error:", response.text[:1000])
            return jsonify({"error": "Transcription failed."}), 502

        transcript = response.json().get("text", "").strip()

        return jsonify({"text": transcript})

    except requests.RequestException as error:
        print("STT connection error:", error)
        return jsonify({"error": "Speech service unavailable."}), 502


# AI ANSWER -> GROQ TTS -> WAV AUDIO FOR ESP32 SPEAKER
@app.route("/audio/speak", methods=["POST"])
def audio_speak():
    if not API_KEY:
        return jsonify({"error": "GROQ_API_KEY is missing."}), 500

    data = request.get_json(silent=True) or {}
    text_to_speak = str(data.get("text", "")).strip()

    if not text_to_speak:
        return jsonify({"error": "Text is required."}), 400

    if len(text_to_speak) > 1800:
        return jsonify({"error": "Text exceeds 1800 characters."}), 400

    language = str(data.get("language", "en")).lower()

    if language not in ("en", "english"):
        return jsonify({
            "error": "Configured Groq TTS voice currently supports English only."
        }), 422

    try:
        response = requests.post(
            "https://api.groq.com/openai/v1/audio/speech",
            headers={
                "Authorization": f"Bearer {API_KEY}",
                "Content-Type": "application/json"
            },
            json={
                "model": TTS_MODEL,
                "voice": TTS_VOICE,
                "input": text_to_speak,
                "response_format": "wav",
                "sample_rate": 24000
            },
            timeout=90
        )

        if not response.ok:
            print("Groq TTS error:", response.text[:1000])
            return jsonify({"error": "Speech generation failed."}), 502

        return send_file(
            io.BytesIO(response.content),
            mimetype="audio/wav",
            as_attachment=False,
            download_name="askwise.wav"
        )

    except requests.RequestException as error:
        print("TTS connection error:", error)
        return jsonify({"error": "Speech service unavailable."}), 502


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
