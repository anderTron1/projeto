import os
from openai import OpenAI
from dotenv import load_dotenv
from app.agent.llm.base import LLMBase
from app.agent.llm.models.system_prompt import SYSTEM_PROMPT

load_dotenv()

class OpenAIAgent(LLMBase):

    def __init__(self):
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.model = os.getenv("OPENAI_MODEL")

    def gerar_texto(self, prompt: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt}
            ]
        )
        return resp.choices[0].message.content
