import os
from openai import OpenAI
from dotenv import load_dotenv
from app.agent.llm.base import LLMBase
from app.agent.llm.models.system_prompt import SYSTEM_PROMPT

load_dotenv()


class OpenAIAgent(LLMBase):

    def __init__(self):
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    def _completar(self, messages: list[dict]) -> str:
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
            )
            return resp.choices[0].message.content
        except Exception as e:
            print(f"Erro na API da OpenAI: {e}")
            return "Desculpe, ocorreu um erro ao gerar o plano de aula."

    def gerar_texto(self, prompt: str) -> str:
        return self._completar([
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ])

    def gerar_texto_com_historico(self, historico: list[dict]) -> str:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}] + historico
        return self._completar(messages)
