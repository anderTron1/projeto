import os
from google import genai
from dotenv import load_dotenv
from app.agent.llm.base import LLMBase
from app.agent.llm.models.system_prompt import SYSTEM_PROMPT

load_dotenv()

class GeminiAgent(LLMBase):

    def __init__(self):
        self.client = genai.Client(
            api_key=os.getenv("GEMINI_API_KEY")
        )
        self.model = os.getenv("GEMINI_MODEL")

    def gerar_texto(self, prompt: str) -> str:
        response = self.client.models.generate_content(
            model=self.model,
            contents=SYSTEM_PROMPT + "\n\n" + prompt
        )
        return response.text
