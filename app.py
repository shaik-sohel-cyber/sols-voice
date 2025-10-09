import customtkinter as ctk
import threading
import queue
import cv2
from PIL import Image, ImageTk
import sounddevice as sd
from vosk import KaldiRecognizer

# Import the initialized models and functions from your engine
from main import (
    TTS_ENGINE,
    EN_MODEL,
    HI_MODEL,
    get_tts_voices,
    speak,
    transcribe_chunk,
    chat_with_llm,
    describe_image_with_llm,
    process_frame_for_feedback
)

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("green")

class VoiceAssistantApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Sols AI Vision Assistant")
        self.geometry("1100x650")

        # --- Configure the main grid layout ---
        self.grid_columnconfigure(0, weight=1, minsize=640)
        self.grid_columnconfigure(1, weight=1, minsize=400)
        self.grid_rowconfigure(0, weight=1)

        # --- Left Frame (Video Feed) ---
        self.video_frame = ctk.CTkFrame(self)
        self.video_frame.grid(row=0, column=0, padx=20, pady=20, sticky="nsew")
        self.video_label_title = ctk.CTkLabel(self.video_frame, text="Live Camera Feed", font=ctk.CTkFont(size=16, weight="bold"))
        self.video_label_title.pack(pady=10)
        self.video_canvas = ctk.CTkLabel(self.video_frame, text="Camera is off")
        self.video_canvas.pack(fill="both", expand=True, padx=10, pady=10)

        # --- Right Frame (Control & Conversation) ---
        self.control_frame = ctk.CTkFrame(self)
        self.control_frame.grid(row=0, column=1, padx=(0, 20), pady=20, sticky="nsew")
        self.control_frame.grid_rowconfigure(3, weight=1)
        self.control_frame.grid_columnconfigure(0, weight=1)
        
        # --- Status Indicator ---
        self.status_frame = ctk.CTkFrame(self.control_frame, fg_color="transparent")
        self.status_frame.grid(row=0, column=0, padx=20, pady=(20, 10), sticky="ew")
        self.status_dot = ctk.CTkFrame(self.status_frame, width=15, height=15, corner_radius=10, fg_color="gray")
        self.status_dot.pack(side="left", padx=(0, 10))
        self.status_label = ctk.CTkLabel(self.status_frame, text="Status: Idle", font=ctk.CTkFont(size=16, weight="bold"))
        self.status_label.pack(side="left")

        self.user_prompt_label = ctk.CTkLabel(self.control_frame, text="You said: --", wraplength=350, anchor="w")
        self.user_prompt_label.grid(row=1, column=0, padx=20, pady=10, sticky="ew")
        
        self.assistant_response_textbox = ctk.CTkTextbox(self.control_frame, wrap="word", font=ctk.CTkFont(size=14))
        self.assistant_response_textbox.grid(row=2, column=0, padx=20, pady=10, sticky="nsew")
        
        # --- Voice Selection ---
        self.voices = get_tts_voices()
        self.voice_names = [v.name for v in self.voices]
        self.selected_voice_id = ctk.StringVar(value=self.voices[0].id if self.voices else "")
        self.voice_menu = ctk.CTkOptionMenu(self.control_frame, variable=self.selected_voice_id, values=self.voice_names, command=self.change_voice)
        self.voice_menu.grid(row=3, column=0, padx=20, pady=10, sticky="sw")
        
        # --- Control Buttons ---
        self.button_frame = ctk.CTkFrame(self.control_frame)
        self.button_frame.grid(row=4, column=0, padx=20, pady=20, sticky="s")
        self.start_button = ctk.CTkButton(self.button_frame, text="Start Assistant", command=self.toggle_assistant)
        self.start_button.pack(side="left", padx=10, pady=10)
        self.detection_button = ctk.CTkButton(self.button_frame, text="Start Camera", command=self.toggle_camera)
        self.detection_button.pack(side="left", padx=10, pady=10)
        
        # --- State and Threading ---
        self.ui_queue = queue.Queue()
        self.assistant_running = False
        self.listen_thread = None
        self.camera_running = False
        self.cap = None
        self.current_frame = None
        self.audio_stream = None

        self.protocol("WM_DELETE_WINDOW", self.on_closing)
        self.process_ui_queue()

    def change_voice(self, choice):
        for voice in self.voices:
            if voice.name == choice:
                self.selected_voice_id.set(voice.id)
                break

    def toggle_assistant(self):
        if self.assistant_running:
            self.assistant_running = False
            self.start_button.configure(text="Start Assistant")
            if self.audio_stream:
                self.audio_stream.stop()
                self.audio_stream = None
        else:
            self.assistant_running = True
            self.start_button.configure(text="Stop Assistant")
            self.listen_thread = threading.Thread(target=self.run_listen_loop, daemon=True)
            self.listen_thread.start()

    def run_listen_loop(self):
        """Handles continuous audio listening and transcription."""
        fs = 16000
        recognizer_en = KaldiRecognizer(EN_MODEL, fs)
        recognizer_hi = KaldiRecognizer(HI_MODEL, fs)

        def audio_callback(indata, frames, time, status):
            if status: print(status)
            self.ui_queue.put(("audio_data", bytes(indata)))

        self.audio_stream = sd.RawInputStream(samplerate=fs, blocksize=8000, dtype='int16', channels=1, callback=audio_callback)
        with self.audio_stream:
            self.update_ui("status", "Listening...")
            self.pulse_animation() # Start pulsing animation
            while self.assistant_running:
                data = self.ui_queue.get()
                if data[0] == "audio_data":
                    en_text = transcribe_chunk(recognizer_en, data[1])
                    hi_text = transcribe_chunk(recognizer_hi, data[1])
                    if en_text or hi_text:
                        # Prioritize Hindi if available, otherwise English
                        chosen_text = hi_text if hi_text else en_text
                        self.update_ui("user_prompt", f"You said: {chosen_text}")
                        # Offload API calls and speaking to another thread to not block listening
                        threading.Thread(target=self.handle_command, args=(chosen_text,), daemon=True).start()
        
        self.update_ui("status", "Idle")
        self.pulse_animation(stop=True) # Stop pulsing animation

    def handle_command(self, user_text):
        """Processes the transcribed text to generate and speak a response."""
        if "what am i doing" in user_text.lower() or "what do you see" in user_text.lower():
            if self.camera_running and self.current_frame is not None:
                self.update_ui("status", "Analyzing visual...")
                description = describe_image_with_llm(self.current_frame)
                self.update_ui("assistant_response", description)
                speak(description, TTS_ENGINE, self.selected_voice_id.get())
            else:
                speak("I can't see anything. Please start the camera first.", TTS_ENGINE, self.selected_voice_id.get())
        else:
            self.update_ui("status", "Thinking...")
            response = chat_with_llm(user_text)
            self.update_ui("assistant_response", response)
            speak(response, TTS_ENGINE, self.selected_voice_id.get())
        
        if self.assistant_running: self.update_ui("status", "Listening...")

    def toggle_camera(self):
        if self.camera_running:
            self.camera_running = False
            self.detection_button.configure(text="Start Camera")
        else:
            self.camera_running = True
            self.detection_button.configure(text="Stop Camera")
            self.cap = cv2.VideoCapture(0)
            self.update_video_feed()

    def update_video_feed(self):
        if not self.camera_running:
            if self.cap: self.cap.release()
            self.cap = None
            self.video_canvas.configure(image=None, text="Camera is off")
            return

        ret, frame = self.cap.read()
        if ret:
            processed_frame = process_frame_for_feedback(frame)
            cv2_image = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(cv2_image)
            ctk_image = ctk.CTkImage(light_image=pil_image, dark_image=pil_image, size=(pil_image.width, pil_image.height))
            self.video_canvas.configure(image=ctk_image, text="")
        self.after(20, self.update_video_feed)

    def update_ui(self, message_type, data):
        self.ui_queue.put((message_type, data))

    def process_ui_queue(self):
        try:
            while not self.ui_queue.empty():
                message_type, data = self.ui_queue.get_nowait()
                if message_type == "status": self.status_label.configure(text=f"Status: {data}")
                elif message_type == "user_prompt": self.user_prompt_label.configure(text=data)
                elif message_type == "assistant_response":
                    self.assistant_response_textbox.configure(state="normal")
                    self.assistant_response_textbox.delete("1.0", "end")
                    self.assistant_response_textbox.insert("1.0", data)
                    self.assistant_response_textbox.configure(state="disabled")
        finally:
            self.after(100, self.process_ui_queue)

    def pulse_animation(self, stop=False):
        if stop or not self.assistant_running:
            self.status_dot.configure(fg_color="gray")
            return
        
        current_color = self.status_dot.cget("fg_color")
        next_color = "gray" if current_color == "#2CC985" else "#2CC985" # Theme green
        self.status_dot.configure(fg_color=next_color)
        self.after(500, self.pulse_animation)

    def on_closing(self):
        print("Closing application...")
        self.assistant_running = False
        self.camera_running = False
        if self.listen_thread: self.listen_thread.join(timeout=0.5)
        self.destroy()

if __name__ == "__main__":
    app = VoiceAssistantApp()
    app.mainloop()