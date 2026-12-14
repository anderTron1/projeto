import os
from groq import Groq
from dotenv import load_dotenv
from app.agent.llm.base import LLMBase, classificar_erro, ERRO_MODELO
from app.agent.llm.models.system_prompt import SYSTEM_PROMPT

load_dotenv()

# Os modelos LLaMA de chat (llama-3.3-70b-versatile, llama-3.1-8b-instant,
# llama-4-scout/maverick) foram desligados no plano gratuito da Groq em 2026.
# Os substitutos oficiais recomendados pela Groq são os modelos GPT-OSS.
MODELO_PADRAO = "openai/gpt-oss-120b"
MODELOS_RESERVA = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]

ERRO_LLM = "Desculpe, ocorreu um erro ao gerar o plano de aula."


class GroqAgent(LLMBase):

    nome = "Groq"

    def __init__(self):
        self.ultimo_erro = None
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"), timeout=90, max_retries=1)
        self.model = os.getenv("GROQ_MODEL") or MODELO_PADRAO

    def _modelos_para_tentar(self) -> list[str]:
        modelos = [self.model] + [m for m in MODELOS_RESERVA if m != self.model]
        return modelos

    def _chamar(self, modelo: str, messages: list[dict]) -> str:
        params = {
            "model": modelo,
            "messages": messages,
            "temperature": 0.7,
            # Limita a saída para não estourar o limite de tokens/minuto do plano gratuito
            "max_completion_tokens": 4096,
        }
        if modelo.startswith("openai/gpt-oss"):
            # Raciocínio curto: mais rápido e consome menos cota
            params["reasoning_effort"] = "low"
        resp = self.client.chat.completions.create(**params)
        return resp.choices[0].message.content

    def _completar(self, messages: list[dict]) -> str:
        self.ultimo_erro = None
        for modelo in self._modelos_para_tentar():
            try:
                texto = self._chamar(modelo, messages)
                if modelo != self.model:
                    print(f"[Groq] Modelo '{self.model}' indisponível; usando '{modelo}'. "
                          f"Atualize GROQ_MODEL no .env.")
                    self.model = modelo
                self.ultimo_erro = None
                return texto
            except Exception as e:
                self.ultimo_erro = classificar_erro(e)
                print(f"[Groq] Erro com o modelo '{modelo}': {type(e).__name__}: {e}")
                if self.ultimo_erro == ERRO_MODELO:
                    continue  # tenta o próximo modelo
                return ERRO_LLM  # rate limit, chave inválida, rede... não adianta trocar
        return ERRO_LLM

    def gerar_texto(self, prompt: str) -> str:
        return self._completar([
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ])

    def gerar_texto_com_historico(self, historico: list[dict]) -> str:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}] + historico
        return self._completar(messages)
