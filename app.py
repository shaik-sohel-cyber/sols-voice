import customtkinter as ctk
import threading
import queue
import cv2
from PIL import Image, ImageTk
from main import (
    record_audio, 
    transcribe_audio, 
    chat_with_llm,
    describe_image_with_llm,
    speak, 
    process_frame_for_feedback
)

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("green")

class VoiceAssistantApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Sols AI Vision Assistant")
        self.geometry("1100x600")

        # --- Configure the main grid layout ---
        self.grid_columnconfigure(0, weight=1, minsize=640)
        self.grid_columnconfigure(1, weight=1, minsize=400)
        self.grid_rowconfigure(0, weight=1)

        # --- Left Frame (Video Feed) ---
        self.video_frame = ctk.CTkFrame(self)
        self.video_frame.grid(row=0, column=0, padx=20, pady=20, sticky="nsew")
        self.video_frame.grid_rowconfigure(1, weight=1)
        self.video_frame.grid_columnconfigure(0, weight=1)

        self.video_label_title = ctk.CTkLabel(self.video_frame, text="Live Camera Feed", font=ctk.CTkFont(size=16, weight="bold"))
        self.video_label_title.grid(row=0, column=0, pady=(10, 0))
        self.video_canvas = ctk.CTkLabel(self.video_frame, text="")
        self.video_canvas.grid(row=1, column=0, sticky="nsew", padx=10, pady=10)

        # --- Right Frame (Control & Conversation) ---
        self.control_frame = ctk.CTkFrame(self)
        self.control_frame.grid(row=0, column=1, padx=(0, 20), pady=20, sticky="nsew")
        self.control_frame.grid_rowconfigure(2, weight=1)
        self.control_frame.grid_columnconfigure(0, weight=1)

        self.status_label = ctk.CTkLabel(self.control_frame, text="Status: Idle", font=ctk.CTkFont(size=16, weight="bold"))
        self.status_label.grid(row=0, column=0, padx=20, pady=(20, 10))
        
        self.user_prompt_label = ctk.CTkLabel(self.control_frame, text="You said: --", wraplength=350, anchor="w")
        self.user_prompt_label.grid(row=1, column=0, padx=20, pady=10, sticky="ew")
        
        self.assistant_response_textbox = ctk.CTkTextbox(self.control_frame, wrap="word", font=ctk.CTkFont(size=14))
        self.assistant_response_textbox.grid(row=2, column=0, padx=20, pady=10, sticky="nsew")
        
        self.button_frame = ctk.CTkFrame(self.control_frame)
        self.button_frame.grid(row=3, column=0, padx=20, pady=20)
        
        self.start_button = ctk.CTkButton(self.button_frame, text="Start Assistant", command=self.toggle_assistant)
        self.start_button.pack(side="left", padx=10, pady=10)
        
        self.detection_button = ctk.CTkButton(self.button_frame, text="Start Camera", command=self.toggle_camera)
        self.detection_button.pack(side="left", padx=10, pady=10)
        
        # --- State and Threading ---
        self.ui_queue = queue.Queue()
        self.assistant_running = False
        self.assistant_thread = None
        self.camera_running = False
        self.cap = None
        self.current_frame = None

        self.protocol("WM_DELETE_WINDOW", self.on_closing)
        self.process_ui_queue()

    def toggle_assistant(self):
        if self.assistant_running:
            self.assistant_running = False
            self.start_button.configure(text="Start Assistant")
        else:
            self.assistant_running = True
            self.start_button.configure(text="Stop Assistant")
            self.assistant_thread = threading.Thread(target=self.run_assistant_loop, daemon=True)
            self.assistant_thread.start()

    def toggle_camera(self):
        if self.camera_running:
            self.camera_running = False
            self.detection_button.configure(text="Start Camera")
            if self.cap: self.cap.release()
            self.cap = None
            self.video_canvas.configure(image=None)
            self.video_canvas.update_idletasks() # Force UI update
        else:
            self.camera_running = True
            self.detection_button.configure(text="Stop Camera")
            self.cap = cv2.VideoCapture(0)
            self.update_video_feed()

    def update_video_feed(self):
        if not self.camera_running or not self.cap: return
        ret, frame = self.cap.read()
        if ret:
            self.current_frame = frame.copy() # Store a copy for the vision model
            processed_frame = process_frame_for_feedback(frame)
            
            # Get current canvas dimensions for proper resizing
            w = self.video_canvas.winfo_width()
            h = self.video_canvas.winfo_height()
            if w > 1 and h > 1:
                # Resize to fit the canvas while maintaining aspect ratio
                aspect_ratio = processed_frame.shape[1] / processed_frame.shape[0]
                new_w = w
                new_h = int(w / aspect_ratio)
                if new_h > h:
                    new_h = h
                    new_w = int(h * aspect_ratio)
                
                cv2_image = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(cv2_image)
                pil_image = pil_image.resize((new_w, new_h), Image.LANCZOS)
                
                ctk_image = ctk.CTkImage(light_image=pil_image, dark_image=pil_image, size=(pil_image.width, pil_image.height))
                self.video_canvas.configure(image=ctk_image)
            self.after(20, self.update_video_feed)

    def run_assistant_loop(self):
        while self.assistant_running:
            self.update_ui("status", "Listening...")
            audio = record_audio(duration=5)
            self.update_ui("status", "Transcribing...")
            user_text = transcribe_audio(audio)
            self.update_ui("user_prompt", f"You said: {user_text}")

            if not user_text.strip():
                self.update_ui("status", "No speech detected. Idling...")
                continue

            # Check for vision-related commands
            vision_commands = ["what am i doing", "what do you see", "describe this", "look at me"]
            if any(command in user_text.lower() for command in vision_commands):
                if self.camera_running and self.current_frame is not None:
                    self.update_ui("status", "Analyzing visual...")
                    description = describe_image_with_llm(self.current_frame)
                    self.update_ui("assistant_response", description)
                    self.update_ui("status", "Speaking...")
                    speak(description)
                else:
                    response = "I can't see anything. Please start the camera first."
                    self.update_ui("assistant_response", response)
                    self.update_ui("status", "Speaking...")
                    speak(response)
            else:
                self.update_ui("status", "Thinking...")
                response = chat_with_llm(user_text)
                self.update_ui("assistant_response", response)
                self.update_ui("status", "Speaking...")
                speak(response)
        
        self.update_ui("status", "Assistant is stopped.")

    def update_ui(self, message_type, data):
        self.ui_queue.put((message_type, data))

    def process_ui_queue(self):
        try:
            while not self.ui_queue.empty():
                message_type, data = self.ui_queue.get_nowait()
                if message_type == "status": 
                    self.status_label.configure(text=f"Status: {data}")
                elif message_type == "user_prompt": 
                    self.user_prompt_label.configure(text=data)
                elif message_type == "assistant_response":
                    self.assistant_response_textbox.configure(state="normal")
                    self.assistant_response_textbox.delete("0.0", "end")
                    self.assistant_response_textbox.insert("0.0", data)
                    self.assistant_response_textbox.configure(state="disabled")
        finally:
            self.after(100, self.process_ui_queue)

    def on_closing(self):
        print("Closing application...")
        self.assistant_running = False
        self.camera_running = False
        if self.cap: self.cap.release()
        self.destroy()

if __name__ == "__main__":
    app = VoiceAssistantApp()
    app.mainloop()