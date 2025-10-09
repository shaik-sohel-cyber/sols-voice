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

# --- One-time Initialization of MediaPipe Components ---
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, min_detection_confidence=0.5)

# --- One-time Initialization of Vosk Models ---
try:
    from vosk import Model, KaldiRecognizer, SetLogLevel
    SetLogLevel(0) # Suppress Vosk log messages
    
    # Load English model
    en_model_path = os.path.join(os.path.dirname(__file__), "models", "vosk-model-small-en-us-0.15")
    if not os.path.exists(en_model_path):
        raise FileNotFoundError(f"English Vosk model not found at {en_model_path}.")
    en_model = Model(en_model_path)
    
    # Load Hindi model
    hi_model_path = os.path.join(os.path.dirname(__file__), "models", "vosk-model-small-hi-0.22")
    if not os.path.exists(hi_model_path):
        raise FileNotFoundError(f"Hindi Vosk model not found at {hi_model_path}.")
    hi_model = Model(hi_model_path)
    
    print("Vosk models loaded successfully.")
except ImportError:
    print("Vosk library not found. Please install with 'pip install vosk'.")
    en_model, hi_model = None, None
except Exception as e:
    print(f"Error loading Vosk models: {e}")
    en_model, hi_model = None, None

# --- Core Functions ---

def record_audio(duration=5, fs=16000):
    """Records audio from the microphone for a specified duration."""
    print("Listening...")
    try:
        recording = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='int16')
        sd.wait()
        print("Recording finished.")
        return np.squeeze(recording)
    except Exception as e:
        print(f"Audio recording failed: {e}")
        return None

def transcribe_audio(audio, fs=16000):
    """Transcribes an audio recording using multiple Vosk models."""
    if audio is None or en_model is None or hi_model is None:
        return ""
    
    en_rec = KaldiRecognizer(en_model, fs)
    hi_rec = KaldiRecognizer(hi_model, fs)
    
    en_rec.AcceptWaveform(audio.tobytes())
    hi_rec.AcceptWaveform(audio.tobytes())
    
    en_result = json.loads(en_rec.FinalResult())
    hi_result = json.loads(hi_rec.FinalResult())
    
    en_text = en_result.get("text", "")
    hi_text = hi_result.get("text", "")
    
    print(f"English Transcription: '{en_text}'")
    print(f"Hindi Transcription: '{hi_text}'")
    
    # Simple logic to choose the most likely language
    if en_text and not hi_text:
        return en_text
    elif hi_text and not en_text:
        return hi_text
    elif en_text and hi_text:
        # If both models return a result, you might have to check confidence scores.
        # For simplicity, we'll return the English one as a default.
        return en_text
    
    return ""

def chat_with_llm(prompt):
    """Sends a text-based prompt to the LLM and returns the response."""
    load_dotenv()
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key: return "Error: OPENROUTER_API_KEY not set in .env file."
    
    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}"}
    data = {
        "model": "x-ai/grok-4-fast:free",
        "messages": [{"role": "user", "content": prompt}]
    }
    try:
        response = requests.post(url, headers=headers, json=data)
        response.raise_for_status()
        result = response.json()
        return result["choices"][0]["message"]["content"].strip()
    except requests.exceptions.RequestException as e:
        print(f"API Request failed: {e}")
        return "Sorry, I couldn't connect to the server."

def describe_image_with_llm(frame):
    """Encodes a frame and sends it to a Vision-Language Model."""
    load_dotenv()
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key: return "Error: OPENROUTER_API_KEY not set in .env file."

    _, buffer = cv2.imencode(".jpg", frame)
    base64_image = base64.b64encode(buffer).decode("utf-8")
    
    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}"}
    data = {
        "model": "liuhaotian/llava-yi-34b", 
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}},
                    {"type": "text", "text": "Describe what the person in the image is doing. Keep the response concise and under 30 words."}
                ]
            }
        ]
    }
    try:
        response = requests.post(url, headers=headers, json=data)
        response.raise_for_status()
        result = response.json()
        return result["choices"][0]["message"]["content"].strip()
    except requests.exceptions.RequestException as e:
        print(f"API Request failed: {e}")
        return "Sorry, I couldn't analyze the image due to a connection issue."

def speak(text):
    """Converts text to speech using pyttsx3."""
    if not text: return
    try:
        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()
    except Exception as e:
        print(f"Text-to-speech failed: {e}")

def process_frame_for_feedback(frame):
    """Processes a frame just for visual feedback (drawing landmarks)."""
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results_face = face_mesh.process(rgb_frame)

    expression = "Neutral"
    if results_face.multi_face_landmarks:
        for face_landmarks in results_face.multi_face_landmarks:
            h, w, _ = frame.shape
            left_mouth = face_landmarks.landmark[61]
            right_mouth = face_landmarks.landmark[291]
            mouth_width = abs(right_mouth.x - left_mouth.x) * w
            if mouth_width > 90: expression = "Smiling"
            mp_drawing.draw_landmarks(frame, face_landmarks, mp_face_mesh.FACEMESH_CONTOURS)
    
    cv2.putText(frame, f"Expression: {expression}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    return frame