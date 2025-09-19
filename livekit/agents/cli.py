class cli:
    @staticmethod
    def run_app(options):
        import asyncio
        from livekit.agents.job_context import JobContext
        ctx = JobContext()
        asyncio.run(options.entrypoint_fnc(ctx))