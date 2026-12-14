import os
import time
from google import genai
from dotenv import load_dotenv
from app.agent.llm.base import (
    LLMBase, classificar_erro, ERRO_INDISPONIVEL, ERRO_LIMITE, ERRO_MODELO,
)
from app.agent.llm.models.system_prompt import SYSTEM_PROMPT

load_dotenv()

ERRO_LLM = "Desculpe, ocorreu um erro ao gerar o plano de aula."

# Esperas (segundos) entre novas tentativas quando o Gemini responde
# 503 "high demand" / 429 — erros temporários que costumam passar rápido.
ESPERAS_RETRY = (3, 8)


class GeminiAgent(LLMBase):

    nome = "Gemini"

    def __init__(self):
        self.client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        self.model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        # Modelos alternativos (separados por vírgula) usados se o principal
        # estiver sobrecarregado ou indisponível. Ex.: GEMINI_MODELOS_RESERVA=gemini-2.5-flash-lite
        reservas = os.getenv("GEMINI_MODELOS_RESERVA", "")
        self.reservas = [m.strip() for m in reservas.split(",") if m.strip() and m.strip() != self.model]
        self.ultimo_erro = None

    def _montar_prompt(self, historico: list[dict]) -> str:
        partes = [SYSTEM_PROMPT, ""]
        for msg in historico:
            role = "Usuário" if msg["role"] == "user" else "Assistente"
            partes.append(f"{role}: {msg['content']}")
        return "\n\n".join(partes)

    def _chamar(self, modelo: str, contents: str) -> str:
        response = self.client.models.generate_content(model=modelo, contents=contents)
        return response.text

    def _gerar(self, contents: str) -> str:
        self.ultimo_erro = None
        for modelo in [self.model] + self.reservas:
            for tentativa in range(len(ESPERAS_RETRY) + 1):
                try:
                    texto = self._chamar(modelo, contents)
                    if not texto:
                        raise ValueError("Resposta vazia do Gemini")
                    self.ultimo_erro = None
                    return texto
                except Exception as e:
                    tipo = classificar_erro(e)
                    self.ultimo_erro = tipo
                    print(f"Erro na API do Gemini (modelo '{modelo}', tentativa {tentativa + 1}): {e}")
                    temporario = tipo in (ERRO_INDISPONIVEL, ERRO_LIMITE)
                    if temporario and tentativa < len(ESPERAS_RETRY):
                        time.sleep(ESPERAS_RETRY[tentativa])
                        continue
                    break  # desiste deste modelo
            if self.ultimo_erro not in (ERRO_INDISPONIVEL, ERRO_LIMITE, ERRO_MODELO):
                break  # chave inválida etc.: trocar de modelo não resolve
        return ERRO_LLM

    def gerar_texto(self, prompt: str) -> str:
        return self._gerar(SYSTEM_PROMPT + "\n\n" + prompt)

    def gerar_texto_com_historico(self, historico: list[dict]) -> str:
        return self._gerar(self._montar_prompt(historico))
