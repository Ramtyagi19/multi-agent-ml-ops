import os

class SummarizerAgent:
    def __init__(self, registry=None, *args, **kwargs):
        """
        Initializes the agent. registry is optional to prevent initialization crashes.
        """
        print("✓ Initializing summarizer agent...")
        self.model = None
        
        # 1. Attempt to use registry if provided
        if registry is not None and hasattr(registry, 'get_summarizer'):
            self.model = registry.get_summarizer()
        else:
            # 2. Fallback: Your local model loading logic would go here
            # Example: self.model = load_model("models/summarizer/summarizer_model.keras")
            print("✓ Summarizer agent initialized (no registry/manual mode).")

    async def __call__(self, state: dict) -> dict:
        """
        Summarizes the input text.
        """
        text = state.get("input_text", "")
        
        # Simple summary logic (placeholder for your model)
        summary = text[:200]

        # Return the data in the format the main orchestrator expects
        return {
            "summary": summary
        }