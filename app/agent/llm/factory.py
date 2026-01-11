import os
from .models.openai_agent import OpenAIAgent
from .models.gemini_agent import GeminiAgent
from .models.groq_agent import GroqAgent
from dotenv import load_dotenv

load_dotenv()
def get_llm_agent():
    provider = os.getenv("LLM_PROVIDER", "gemini").lower()

    if provider == "gemini":
        return GeminiAgent()
    elif provider == "groq":
        from .models.groq_agent import GroqAgent
        return GroqAgent()
    else:
        return OpenAIAgent()
