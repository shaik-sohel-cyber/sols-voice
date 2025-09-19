class ChatContext:
    def __init__(self):
        self.messages = []

    def append(self, role, text):
        self.messages.append({"role": role, "text": text})
        return self

class llm:
    ChatContext = ChatContext