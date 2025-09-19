class JobContext:
    async def connect(self, auto_subscribe=None):
        print(f"Connecting with auto_subscribe={auto_subscribe}")
        self.room = "room1"