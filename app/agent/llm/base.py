from abc import ABC, abstractmethod

class LLMBase(ABC):

    @abstractmethod
    def gerar_texto(self, prompt: str) -> str:
        pass
