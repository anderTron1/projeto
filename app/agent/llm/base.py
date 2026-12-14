from abc import ABC, abstractmethod

# Tipos de erro, usados para orientar o usuário com a mensagem certa
ERRO_CHAVE = "chave"            # chave inválida/ausente → precisa corrigir o .env
ERRO_LIMITE = "limite"          # cota/limite de requisições → esperar
ERRO_INDISPONIVEL = "indisponivel"  # servidor sobrecarregado/fora do ar → esperar ou trocar
ERRO_MODELO = "modelo"          # modelo inexistente/desativado → trocar o nome no .env
ERRO_OUTRO = "outro"


def classificar_erro(e: Exception) -> str:
    msg = f"{type(e).__name__} {e}".lower()
    if any(k in msg for k in ("401", "403", "invalid_api_key", "api key", "api_key",
                               "authentication", "permission_denied", "unauthenticated")):
        return ERRO_CHAVE
    if any(k in msg for k in ("model_not_found", "model_decommissioned", "decommissioned",
                               "does not exist", "not found for api version", "is not found",
                               "404")):
        return ERRO_MODELO
    if any(k in msg for k in ("429", "rate_limit", "rate limit", "resource_exhausted",
                               "quota", "413", "too large")):
        return ERRO_LIMITE
    if any(k in msg for k in ("500", "502", "503", "504", "unavailable", "overloaded",
                               "high demand", "timeout", "timed out", "connection")):
        return ERRO_INDISPONIVEL
    return ERRO_OUTRO


class LLMBase(ABC):

    # Nome exibido ao usuário e tipo do último erro (None se a última chamada deu certo)
    nome = "IA"
    ultimo_erro: str | None = None

    @abstractmethod
    def gerar_texto(self, prompt: str) -> str:
        pass

    @abstractmethod
    def gerar_texto_com_historico(self, historico: list[dict]) -> str:
        """
        historico: lista de {"role": "user"|"assistant", "content": "..."}
        O último item deve ser o prompt do usuário atual.
        """
        pass
