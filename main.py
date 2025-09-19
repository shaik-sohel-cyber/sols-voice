import os
import sounddevice as sd
import numpy as np
import openai
import pyttsx3
from dotenv import load_dotenv
import google.generativeai as genai
from vosk import Model, KaldiRecognizer
import json

load_dotenv()

openai.api_key = os.getenv("OPEN_API_KEY")

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

def record_audio(duration=5, fs=16000):
    print("Listening...")
    recording = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='int16')
    sd.wait()
    print("Recording finished.")
    return np.squeeze(recording)

def transcribe_audio(audio, fs=16000):
    model = Model("model")  # Path to your Vosk model folder
    rec = KaldiRecognizer(model, fs)
    rec.AcceptWaveform(audio.tobytes())
    result = json.loads(rec.Result())
    return result.get("text", "")

def chat_with_llm(prompt):
    model = genai.GenerativeModel("gemini-2.0-flash")
    response = model.generate_content(prompt)
    return response.text

def speak(text):
    engine = pyttsx3.init()
    engine.say(text)
    engine.runAndWait()

def main():
    print("Voice assistant started. Press Ctrl+C to exit.")
    while True:
        audio = record_audio(duration=5)
        try:
            user_text = transcribe_audio(audio)
            print(f"You said: {user_text}")
            if not user_text.strip():
                print("No speech detected. Please try again.")
                continue
        except Exception as e:
            print("Could not transcribe audio:", e)
            continue

        response = chat_with_llm(user_text)
        print(f"Assistant: {response}")
        speak(response)

if __name__ == "__main__":
    main()