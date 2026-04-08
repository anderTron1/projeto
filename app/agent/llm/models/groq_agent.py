import os
from groq import Groq
from dotenv import load_dotenv
from app.agent.llm.base import LLMBase
from app.agent.llm.models.system_prompt import SYSTEM_PROMPT
load_dotenv()

class GroqAgent(LLMBase):

    def __init__(self):
        # Certifique-se de ter GROQ_API_KEY no seu .env
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        # Ex: llama-3.3-70b-versatile ou mixtral-8x7b-32768
        self.model = os.getenv("GROQ_MODEL")

    def gerar_texto(self, prompt: str) -> str:
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7 # Ajuste fino para criatividade pedagógica
            )
            return resp.choices[0].message.content
        except Exception as e:
            print(f"Erro na API do Groq: {e}")
            return "Desculpe, ocorreu um erro ao gerar o plano de aula."
    