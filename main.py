import os
import sounddevice as sd
import numpy as np
from vosk import Model, KaldiRecognizer
import json
import pyttsx3
import cv2
import mediapipe as mp
import requests
from dotenv import load_dotenv
import threading

load_dotenv()

# --- Global variables for threading and state management ---
detection_thread = None
stop_detection = threading.Event()
latest_expression = "None"
latest_activity = "None"

# --- Speech-to-Text (Vosk) ---
def record_audio(duration=5, fs=16000):
    print("Listening...")
    recording = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='int16')
    sd.wait()
    print("Recording finished.")
    return np.squeeze(recording)

def transcribe_audio(audio, fs=16000):
    # This can be slow, consider initializing the model only once at the start
    model = Model(os.path.join(os.path.dirname(__file__), "model")) # Path to vosk model folder
    rec = KaldiRecognizer(model, fs)
    rec.AcceptWaveform(audio.tobytes())
    result = json.loads(rec.FinalResult()) # Use FinalResult for better accuracy
    return result.get("text", "")

# --- LLM (OpenRouter) ---
def chat_with_llm(prompt):
    api_key = os.getenv("OPENROUTER_API_KEY")
    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    data = {
        "model": "openrouter/sonoma-sky-alpha",  # A reliable free model
        "messages": [
            {"role": "system", "content": "You are a helpful voice assistant. Respond concisely and clearly."},
            {"role": "user", "content": prompt}
        ]
    }
    try:
        response = requests.post(url, headers=headers, json=data)
        response.raise_for_status() # Will raise an exception for bad status codes
        result = response.json()
        print("OpenRouter response:", result)  # Debug print
        if "choices" in result and result["choices"]:
            return result["choices"][0]["message"]["content"].strip()
        else:
            return f"Error: {result.get('error', {'message': 'No response found'})['message']}"
    except requests.exceptions.RequestException as e:
        print(f"API Request failed: {e}")
        return "Sorry, I couldn't connect to the server."

# --- Text-to-Speech (pyttsx3) ---
def speak(text):
    if not text:
        return
    engine = pyttsx3.init()
    engine.say(text)
    engine.runAndWait()

# --- Face Detection & Activity Recognition (Modified for Threading) ---
def detect_face_and_activity(stop_event):
    global latest_expression, latest_activity
    mp_face_mesh = mp.solutions.face_mesh
    mp_pose = mp.solutions.pose
    mp_drawing = mp.solutions.drawing_utils
    drawing_spec = mp_drawing.DrawingSpec(thickness=1, circle_radius=1)

    face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, min_detection_confidence=0.5)
    pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
    
    cap = cv2.VideoCapture(0)

    while not stop_event.is_set():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        results_face = face_mesh.process(rgb_frame)
        results_pose = pose.process(rgb_frame)

        expression = "Neutral"
        activity = "Neutral Pose"

        if results_face.multi_face_landmarks:
            for face_landmarks in results_face.multi_face_landmarks:
                h, w, _ = frame.shape
                left_mouth = face_landmarks.landmark[61]
                right_mouth = face_landmarks.landmark[291]
                mouth_top = face_landmarks.landmark[13]
                mouth_bottom = face_landmarks.landmark[14]
                mouth_width = abs(right_mouth.x - left_mouth.x) * w
                mouth_height = abs(mouth_bottom.y - mouth_top.y) * h
                
                if mouth_height > 25:
                    expression = "Mouth Open"
                elif mouth_width > 90: # Adjusted threshold
                    expression = "Smiling"
                
                mp_drawing.draw_landmarks(frame, face_landmarks, mp_face_mesh.FACEMESH_CONTOURS, drawing_spec, drawing_spec)
        
        if results_pose.pose_landmarks:
            landmarks = results_pose.pose_landmarks.landmark
            left_wrist = landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value]
            left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
            
            if left_wrist.visibility > 0.5 and left_wrist.y < left_shoulder.y:
                activity = "Hand Raised"

            mp_drawing.draw_landmarks(frame, results_pose.pose_landmarks, mp_pose.POSE_CONNECTIONS)
        
        latest_expression = expression
        latest_activity = activity
        
        cv2.putText(frame, f"Expression: {expression}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, f"Activity: {activity}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow('Face & Activity Detection', frame)

        if cv2.waitKey(5) & 0xFF == ord('q'):
            stop_event.set()
    
    cap.release()
    cv2.destroyAllWindows()
    print("✅ Detection stopped.")

# --- Main Assistant Loop ---
def main():
    global detection_thread
    print("Voice assistant started. Press Ctrl+C to exit.")
    
    try:
        while True:
            audio = record_audio(duration=5)
            user_text = transcribe_audio(audio)
            print(f"You said: {user_text}")

            if not user_text.strip():
                print("No speech detected.")
                continue

            lower_user_text = user_text.lower()

            if "detect face" in lower_user_text or "start detection" in lower_user_text:
                if detection_thread is None or not detection_thread.is_alive():
                    stop_detection.clear()
                    detection_thread = threading.Thread(target=detect_face_and_activity, args=(stop_detection,))
                    detection_thread.daemon = True
                    detection_thread.start()
                    speak("Starting detection. The camera window will open.")
                else:
                    speak("Detection is already running.")
            
            elif "stop detection" in lower_user_text:
                if detection_thread and detection_thread.is_alive():
                    speak("Stopping detection.")
                    stop_detection.set()
                    detection_thread.join() # Wait for the thread to finish
                    detection_thread = None
                else:
                    speak("Detection is not currently running.")

            elif "what am i doing" in lower_user_text or "how do i look" in lower_user_text:
                if detection_thread and detection_thread.is_alive():
                    response = f"Based on the camera, you appear to be {latest_expression} with a {latest_activity}."
                    print(f"Assistant: {response}")
                    speak(response)
                else:
                    speak("I can't tell, the camera detection is not running. Say 'start detection' to turn it on.")

            else:
                response = chat_with_llm(user_text)
                print(f"Assistant: {response}")
                speak(response)
                
    except KeyboardInterrupt:
        print("\nExiting assistant.")
    finally:
        if detection_thread and detection_thread.is_alive():
            print("Cleaning up detection thread...")
            stop_detection.set()
            detection_thread.join()

if __name__ == "__main__":
    main()