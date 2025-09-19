class VoiceAssistant:
    def __init__(self, vad, sst, llm, tts, chat_ctx):
        self.vad = vad
        self.sst = sst
        self.llm = llm
        self.tts = tts
        self.chat_ctx = chat_ctx

    def start(self, room):
        print(f"VoiceAssistant started in room: {room}")

    async def say(self, text, allow_interrupt=False):
        print(f"Assistant says: {text} (interrupt={allow_interrupt})")