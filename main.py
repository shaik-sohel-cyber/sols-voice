import os
import sounddevice as sd
import numpy as np
import pyttsx3
from dotenv import load_dotenv
import requests
import cv2
import mediapipe as mp
import base64
import json

load_dotenv()

# --- 1. ONE-TIME INITIALIZATION OF ALL MODELS ---
print("Initializing models, please wait...")

# -- Text-to-Speech Engine --
try:
    TTS_ENGINE = pyttsx3.init()
except Exception as e:
    print(f"🔴 ERROR: Could not initialize TTS engine: {e}")
    TTS_ENGINE = None

# -- Vosk Speech-to-Text Models --
try:
    from vosk import Model, KaldiRecognizer, SetLogLevel
    SetLogLevel(-1)  # Suppress Vosk log messages
    
    # English model
    EN_MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "vosk-model-small-en-us-0.15")
    if not os.path.exists(EN_MODEL_PATH): raise FileNotFoundError("English Vosk model not found.")
    EN_MODEL = Model(EN_MODEL_PATH)
    
    # Hindi model
    HI_MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "vosk-model-small-hi-0.22")
    if not os.path.exists(HI_MODEL_PATH): raise FileNotFoundError("Hindi Vosk model not found.")
    HI_MODEL = Model(HI_MODEL_PATH)
    
    print("✅ Vosk models loaded.")
except Exception as e:
    print(f"🔴 ERROR loading Vosk models: {e}")
    EN_MODEL, HI_MODEL = None, None

# -- MediaPipe Vision Models --
MP_FACE_MESH = mp.solutions.face_mesh
MP_DRAWING = mp.solutions.drawing_utils
FACE_MESH = MP_FACE_MESH.FaceMesh(max_num_faces=1, min_detection_confidence=0.5)
print("✅ MediaPipe models loaded.")
print("-" * 20)

# --- 2. CORE FUNCTIONS (The "Engine" of your app) ---

def get_tts_voices():
    """Returns a list of available TTS voices."""
    if TTS_ENGINE:
        return TTS_ENGINE.getProperty('voices')
    return []

def speak(text, engine, voice_id=None):
    """Converts text to speech using the initialized engine and an optional voice ID."""
    if not text or not engine: return
    try:
        if voice_id:
            engine.setProperty('voice', voice_id)
        engine.say(text)
        engine.runAndWait()
    except Exception as e:
        print(f"🔴 ERROR in text-to-speech: {e}")

def transcribe_chunk(recognizer, data):
    """Accepts a chunk of audio data for transcription."""
    if recognizer.AcceptWaveform(data):
        result = json.loads(recognizer.Result())
        return result.get("text", "")
    return None

def chat_with_llm(prompt):
    """Sends a text prompt to the LLM and returns the response."""
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key: return "Error: OPENROUTER_API_KEY is not set."
    
    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}"}
    data = {
        "model": "nvidia/nemotron-nano-9b-v2:free", # A reliable free model
        "messages": [{"role": "user", "content": prompt}]
    }
    try:
        response = requests.post(url, headers=headers, json=data, timeout=20)
        response.raise_for_status()
        result = response.json()
        return result["choices"][0]["message"]["content"].strip()
    except requests.exceptions.RequestException as e:
        print(f"🔴 API Request failed: {e}")
        return "Sorry, I couldn't connect to the server."

def describe_image_with_llm(frame):
    """Encodes a frame and sends it to a Vision-Language Model."""
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key: return "Error: OPENROUTER_API_KEY is not set."

    _, buffer = cv2.imencode(".jpg", frame)
    base64_image = base64.b64encode(buffer).decode("utf-8")
    
    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}"}
    data = {
        "model": "liuhaotian/llava-yi-34b", 
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}},
                {"type": "text", "text": "Describe what the person in the image is doing. Be concise."}
            ]
        }]
    }
    try:
        response = requests.post(url, headers=headers, json=data, timeout=20)
        response.raise_for_status()
        result = response.json()
        return result["choices"][0]["message"]["content"].strip()
    except requests.exceptions.RequestException as e:
        print(f"🔴 API Request failed: {e}")
        return "Sorry, I couldn't analyze the image due to a connection issue."

def process_frame_for_feedback(frame):
    """Processes a frame just for visual feedback (drawing landmarks)."""
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results_face = FACE_MESH.process(rgb_frame)

    expression = "Neutral"
    if results_face.multi_face_landmarks:
        for face_landmarks in results_face.multi_face_landmarks:
            h, w, _ = frame.shape
            left_mouth = face_landmarks.landmark[61]
            right_mouth = face_landmarks.landmark[291]
            mouth_width = abs(right_mouth.x - left_mouth.x) * w
            if mouth_width > 90: expression = "Smiling"
            MP_DRAWING.draw_landmarks(frame, face_landmarks, MP_FACE_MESH.FACEMESH_CONTOURS)
    
    cv2.putText(frame, f"Expression: {expression}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    return frame