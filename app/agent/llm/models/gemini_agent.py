import os
from google import genai
from dotenv import load_dotenv
from app.agent.llm.base import LLMBase
from app.agent.llm.models.system_prompt import SYSTEM_PROMPT

load_dotenv()


class GeminiAgent(LLMBase):

    def __init__(self):
        self.client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        self.model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

    def _montar_prompt(self, historico: list[dict]) -> str:
        partes = [SYSTEM_PROMPT, ""]
        for msg in historico:
            role = "Usuário" if msg["role"] == "user" else "Assistente"
            partes.append(f"{role}: {msg['content']}")
        return "\n\n".join(partes)

    def gerar_texto(self, prompt: str) -> str:
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=SYSTEM_PROMPT + "\n\n" + prompt,
            )
            return response.text
        except Exception as e:
            print(f"Erro na API do Gemini: {e}")
            return "Desculpe, ocorreu um erro ao gerar o plano de aula."

    def gerar_texto_com_historico(self, historico: list[dict]) -> str:
        try:
            contents = self._montar_prompt(historico)
            response = self.client.models.generate_content(
                model=self.model,
                contents=contents,
            )
            return response.text
        except Exception as e:
            print(f"Erro na API do Gemini: {e}")
            return "Desculpe, ocorreu um erro ao gerar o plano de aula."
