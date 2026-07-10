from abc import ABC, abstractmethod


class LLMBase(ABC):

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
