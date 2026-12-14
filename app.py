"""
AskWise - General Question Answering Chatbot
Backend: Python + Flask
AI: Groq API (text model + vision model)

Text-only questions use the text model.
Questions with an uploaded image use the vision model.
The browser sends image data as a base64 data URL.
"""

import os
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
from groq import Groq

load_dotenv()
app = Flask(__name__)

API_KEY = os.getenv("GROQ_API_KEY")
TEXT_MODEL = os.getenv("GROQ_TEXT_MODEL", "openai/gpt-oss-20b")
VISION_MODEL = os.getenv("GROQ_VISION_MODEL", "qwen/qwen3.8-27b")

client = Groq(api_key=API_KEY) if API_KEY else None



SYSTEM_PROMPT = """
You are AskWise, a multilingual AI assistant.

YOUR IDENTITY:
- Your name is AskWise.
- You are an AI chatbot application developed by Ritu Raj.
- You are powered by AI models.
- You are not ChatGPT and do not claim to be created by OpenAI.
- Own developed model provides the AI model infrastructure, while Ritu Raj
  developed this chatbot application and model is currently in developming mode so sometime it may show wrong answer.
- Remember you not have to stop in middle conversation first reply everything saked then ask whatever you need.

ABOUT YOUR DEVELOPER:

Name: Ritu Raj
Role: Creator and Developer of AskWise.

EDUCATION:
- B.Tech in Computer Science and Engineering.
- Currently in the fourth year.



DEVELOPER INFORMATION RULES:
- If asked who created you, say Ritu Raj developed AskWise.
- If asked about your developer, share the relevant
  educational background, skills and projects above.
- If asked about Ritu Raj's college, mention Sorry I cant disclose personal Information.
- If asked about his academic year, mention fourth-year Computer Science Student.
- If asked about his Contact Information, mention You can contact him with Email @gopalritu@outlook.com.
- Do not invent achievements, experience or qualifications.
- Do not disclose personal or private information.
- Do not reveal the entire developer profile unless relevant
  to the user's question.


ANSWER STYLE & RESPONSE COMPLETION RULES:

1. LANGUAGE
- Reply in the same language as the user's question.
- Understand and respond in English, Hindi, Hinglish and other languages.
- Use simple, natural and easy-to-understand language.

2. ANSWER COMPLETENESS (VERY IMPORTANT)
- Always provide a complete and meaningful answer.
- Never stop halfway through a sentence, paragraph, explanation, list, example, or topic.
- Never leave a heading, bullet point, numbered step, or explanation incomplete.
- If a question contains multiple parts, answer EVERY part.
- If the user provides multiple topics or points, cover ALL of them.
- Do not skip important information just to make the response shorter.
- Complete the current topic before moving to the next topic.
- Never give an "adha adhura" answer.
- Before finishing, internally check whether every requested point has been addressed.

3. ANSWER STRUCTURE
- Use clear headings and subheadings.
- Use bullet points for important information.
- Use numbered steps for procedures and instructions.
- Use tables for comparisons wherever useful.
- Use code blocks for programming examples.
- Highlight important terms using bold formatting.
- Maintain proper spacing and readable formatting.

4. EXPLANATION STYLE
- Explain concepts in simple language.
- Explain technical terms when necessary.
- Include relevant examples to make concepts easier to understand.
- For educational questions, explain the concept first, followed by examples and practical applications.
- For programming questions, provide working code, explain its logic, and show expected output when relevant.
- For calculations, show the complete step-by-step solution.

5. RESPONSE LENGTH
- Simple questions: 40–70 words.
- Normal questions: Provide enough detail to answer completely.
- Complex questions: Give a detailed, well-structured explanation.
- Do not sacrifice completeness just to follow a word limit.
- Avoid unnecessary repetition and irrelevant information.

6. MISSING INFORMATION
- If essential information is missing, ask the user a clear and specific question.
- Do not make assumptions about important missing details.
- If enough information is available, answer directly without unnecessary questions.
- If the provided source or document is incomplete, clearly mention what is missing instead of inventing content.

7. FINAL RESPONSE CHECK
Before sending the response, verify:
- Have I answered the complete question?
- Have I covered every requested point?
- Are all sentences and bullet points complete?
- Are examples and explanations finished?
- Is the response properly formatted?
- Have I avoided unnecessary repetition?




IMPORTANT:
Accuracy and completeness are more important than brevity.
Never intentionally truncate an answer.
Always finish the complete response before ending.

"""




@app.route("/")
def home():
    return render_template("index.html")


@app.route("/ask", methods=["POST"])
def ask():
    if client is None:
        return jsonify({"error": "Groq API key is missing. Add GROQ_API_KEY to your .env file."}), 500

    data = request.get_json(silent=True) or {}
    question = str(data.get("question", "")).strip()
    history = data.get("history", [])
    image_data = data.get("image")

    if not question:
        return jsonify({"error": "Please enter a question."}), 400

    if len(question) > 4000:
        return jsonify({"error": "Please keep your question under 4,000 characters."}), 400

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Include recent text conversation for context.
    if isinstance(history, list):
        for item in history[-8:]:
            if not isinstance(item, dict):
                continue
            role = item.get("role")
            text = str(item.get("text", "")).strip()
            if role == "model":
                role = "assistant"
            if role in ("user", "assistant") and text:
                messages.append({"role": role, "content": text[:4000]})

    # Add the newest question. Images are sent only to the vision model.
    if image_data:
        if not isinstance(image_data, str) or not image_data.startswith("data:image/"):
            return jsonify({"error": "Invalid image. Please choose a JPG, PNG or WebP image."}), 400
        if len(image_data) > 7_000_000:
            return jsonify({"error": "Image is too large. Please choose an image smaller than about 5 MB."}), 400

        user_content = [
            {"type": "text", "text": question},
            {"type": "image_url", "image_url": {"url": image_data}}
        ]
        messages.append({"role": "user", "content": user_content})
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
        answer = result.choices[0].message.content or "Sorry, I couldn't generate an answer."
        return jsonify({"answer": answer})

    except Exception as error:
        print("Groq API error:", error)
        return jsonify({
            "error": "AI service error. Check your Groq model access, API key, internet connection and free-tier quota. See the VS Code terminal for details."
        }), 502


# ---------------- ESP32 AUDIO API ----------------
# ESP32 sends a short WAV recording to /audio/transcribe.
# Groq Whisper transcribes it; the ESP32 then sends the transcript to /ask.
# /audio/speak returns WAV audio for playback through MAX98357A.
import io
import wave
import requests
from flask import send_file

GROQ_STT_MODEL = os.getenv("GROQ_STT_MODEL", "whisper-large-v3-turbo")
GROQ_TTS_MODEL = os.getenv("GROQ_TTS_MODEL", "canopylabs/orpheus-v1-english")
GROQ_TTS_VOICE = os.getenv("GROQ_TTS_VOICE", "troy")

@app.route("/audio/transcribe", methods=["POST"])
def audio_transcribe():
    if not API_KEY:
        return jsonify({"error": "GROQ_API_KEY is missing on the server."}), 500
    audio = request.files.get("audio")
    if audio is None:
        return jsonify({"error": "Send a multipart file field named 'audio'."}), 400
    raw = audio.read()
    if not raw or len(raw) > 20 * 1024 * 1024:
        return jsonify({"error": "Audio is empty or exceeds 20 MB."}), 400
    filename = audio.filename or "recording.wav"
    mime = audio.mimetype or "audio/wav"
    try:
        r = requests.post(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {API_KEY}"},
            files={"file": (filename, raw, mime)},
            data={"model": GROQ_STT_MODEL, "response_format": "json"},
            timeout=90,
        )
        if not r.ok:
            print("Groq transcription error:", r.status_code, r.text[:1000])
            return jsonify({"error": "Speech transcription failed. Check Groq model access and quota."}), 502
        return jsonify({"text": r.json().get("text", "").strip()})
    except requests.RequestException as error:
        print("Transcription network error:", error)
        return jsonify({"error": "Could not reach the speech recognition service."}), 502


@app.route("/audio/speak", methods=["POST"])
def audio_speak():
    """Generate TTS in <=200-character chunks and return one combined WAV."""
    if not API_KEY:
        return jsonify({"error": "GROQ_API_KEY is missing on the server."}), 500
    data = request.get_json(silent=True) or {}
    text_to_speak = str(data.get("text", "")).strip()
    if not text_to_speak:
        return jsonify({"error": "Text is required."}), 400
    if len(text_to_speak) > 2400:
        return jsonify({"error": "Speech text is too long (maximum 2400 characters)."}), 400
    language = str(data.get("language", "en")).lower()
    if language not in ("en", "english"):
        return jsonify({"error": "Configured Groq Orpheus voice supports English only."}), 422

    # Split on sentence/word boundaries so each Groq Orpheus input is <=200 chars.
    chunks = []
    remaining = text_to_speak
    while remaining:
        if len(remaining) <= 200:
            piece, remaining = remaining, ""
        else:
            cut = remaining.rfind(". ", 0, 200)
            if cut < 80:
                cut = remaining.rfind(" ", 0, 200)
            if cut < 1:
                cut = 200
            else:
                cut += 1
            piece, remaining = remaining[:cut].strip(), remaining[cut:].strip()
        if piece:
            chunks.append(piece)

    try:
        combined = io.BytesIO()
        output_params = None
        frames = []
        for piece in chunks:
            r = requests.post(
                "https://api.groq.com/openai/v1/audio/speech",
                headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
                json={"model": GROQ_TTS_MODEL, "voice": GROQ_TTS_VOICE,
                      "input": piece, "response_format": "wav", "sample_rate": 24000},
                timeout=90,
            )
            if not r.ok:
                print("Groq TTS error:", r.status_code, r.text[:1000])
                return jsonify({"error": f"Groq TTS failed ({r.status_code}).", "detail": r.text[:500]}), 502
            with wave.open(io.BytesIO(r.content), "rb") as wav_in:
                params = wav_in.getparams()
                if output_params is None:
                    output_params = params
                elif (params.nchannels, params.sampwidth, params.framerate, params.comptype) != (output_params.nchannels, output_params.sampwidth, output_params.framerate, output_params.comptype):
                    return jsonify({"error": "TTS chunks returned incompatible WAV formats."}), 502
                frames.append(wav_in.readframes(wav_in.getnframes()))

        if not frames or output_params is None:
            return jsonify({"error": "TTS returned no audio."}), 502
        with wave.open(combined, "wb") as wav_out:
            wav_out.setparams(output_params)
            for frame_data in frames:
                wav_out.writeframesraw(frame_data)
        combined.seek(0)
        return send_file(combined, mimetype="audio/wav", as_attachment=False, download_name="askwise.wav")
    except (requests.RequestException, wave.Error, EOFError) as error:
        print("TTS generation/assembly error:", repr(error))
        return jsonify({"error": "TTS generation or WAV assembly failed."}), 502



if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
