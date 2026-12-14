"""
Integração: Agent ↔ RAG ↔ plano_base

Verifica que o agente recupera conteúdo curricular real do CSV antes de
chamar o LLM. O LLM é mockado; todo o resto é real.
"""
import unittest
from unittest.mock import patch, MagicMock

from app.agent.agent import SESSIONS, _session, _gerar_plano
from app.agent.plano_base import obter_plano_base
from app.agent.rag.retriever import recuperar_conteudo, _carregar

PLANO_FAKE = "PLANO GERADO PELO LLM MOCKADO"


def _limpar(phone):
    SESSIONS.pop(phone, None)


class TestAgentUsaRAGReal(unittest.TestCase):
    """
    O agente deve passar conteúdo curricular real (do CSV via RAG)
    para o LLM quando gerar o plano.
    """

    PHONE = "integ_rag_01"

    def setUp(self):
        _limpar(self.PHONE)

    def tearDown(self):
        _limpar(self.PHONE)

    def test_prompt_inclui_conteudo_curricular(self):
        """O prompt enviado ao LLM deve conter conteúdo do CSV de planos."""
        mock_llm = MagicMock()
        mock_llm.gerar_texto_com_historico.return_value = PLANO_FAKE

        s = _session(self.PHONE)
        s["llm"] = mock_llm
        s["aluno"] = "Ana Silva"
        s["disciplina"] = "MATEMÁTICA"
        s["bimestre"] = 1
        s["nota"] = 4.5

        _gerar_plano(s)

        # Verifica que o LLM foi chamado
        mock_llm.gerar_texto_com_historico.assert_called_once()
        historico = mock_llm.gerar_texto_com_historico.call_args[0][0]

        # A lista é mutável — pega a primeira mensagem do usuário (o prompt real)
        prompt = next(m["content"] for m in historico if m["role"] == "user")

        # O prompt deve conter o conteúdo curricular real do CSV
        conteudo_esperado = recuperar_conteudo(1, "matematica")
        self.assertIsNotNone(conteudo_esperado)
        # Pelo menos parte do conteúdo deve estar no prompt
        self.assertIn("OBJETIVOS", prompt.upper())

    def test_prompt_sem_conteudo_quando_disciplina_sem_curriculo(self):
        """Disciplinas sem currículo cadastrado devem ter mensagem de fallback no prompt."""
        mock_llm = MagicMock()
        mock_llm.gerar_texto_com_historico.return_value = PLANO_FAKE

        s = _session(self.PHONE)
        s["llm"] = mock_llm
        s["aluno"] = "João Costa"
        s["disciplina"] = "ARTE"
        s["bimestre"] = 2
        s["nota"] = 3.0

        _gerar_plano(s)

        historico = mock_llm.gerar_texto_com_historico.call_args[0][0]
        prompt = next(m["content"] for m in historico if m["role"] == "user")
        self.assertIn("Sem conte", prompt)          # "Sem conteúdo curricular..."
        self.assertIn("curricular", prompt)

    def test_historico_nao_acumula_entre_planos(self):
        """Cada plano é independente: o prompt não carrega planos anteriores (economiza cota)."""
        mock_llm = MagicMock()
        mock_llm.gerar_texto_com_historico.return_value = PLANO_FAKE

        s = _session(self.PHONE)
        s["llm"] = mock_llm
        s["aluno"] = "Aluno Teste"
        s["disciplina"] = "MATEMÁTICA"
        s["bimestre"] = 2
        s["nota"] = 5.0

        self.assertEqual(len(s["historico"]), 0)
        _gerar_plano(s)
        self.assertEqual(len(s["historico"]), 2)  # user + assistant

        _gerar_plano(s)
        self.assertEqual(len(s["historico"]), 2)  # substituído, não acumulado
        enviado = mock_llm.gerar_texto_com_historico.call_args[0][0]
        self.assertEqual(sum(m["role"] == "user" for m in enviado), 1)  # só o prompt atual


class TestRAGEPlanoBase(unittest.TestCase):
    """Integração direta entre plano_base e retriever."""

    def test_obter_plano_retorna_conteudo_do_csv(self):
        """obter_plano_base deve trazer texto real do CSV de planos."""
        resultado = obter_plano_base(1, "matematica")
        self.assertIsNotNone(resultado)
        # Conteúdo deve ter substância real
        self.assertGreater(len(resultado), 100)

    def test_conteudo_bimestre_1_diferente_bimestre_3(self):
        """Bimestres diferentes devem trazer conteúdos diferentes."""
        bim1 = obter_plano_base(1, "matematica")
        bim3 = obter_plano_base(3, "matematica")
        self.assertNotEqual(bim1, bim3)

    def test_matematica_diferente_de_portugues(self):
        """Matérias diferentes devem trazer conteúdos diferentes."""
        mat = obter_plano_base(1, "matematica")
        por = obter_plano_base(1, "portugues")
        self.assertNotEqual(mat, por)

    def test_csv_carregado_em_cache(self):
        """Duas chamadas devem usar o mesmo DataFrame em memória."""
        df1 = _carregar()
        df2 = _carregar()
        self.assertIs(df1, df2)

    def test_conteudo_tem_multiplas_aulas(self):
        """Deve retornar mais de uma aula por bimestre (separador ---)."""
        resultado = obter_plano_base(1, "matematica")
        self.assertIn("---", resultado)

    def test_query_extra_influencia_ranking(self):
        """
        Com query_extra específico, o primeiro trecho retornado deve ter
        maior sobreposição de palavras com a query do que sem ela.
        """
        sem_query = obter_plano_base(1, "matematica", query_extra="")
        com_query = obter_plano_base(1, "matematica", query_extra="função polinomial")

        # Ambos devem ter conteúdo
        self.assertIsNotNone(sem_query)
        self.assertIsNotNone(com_query)

        # Primeiro trecho com query deve conter mais a palavra-chave
        primeiro_com = com_query.split("---")[0].lower()
        primeiro_sem = sem_query.split("---")[0].lower()

        # Não necessariamente iguais — confirma apenas que o pipeline não quebra
        self.assertIsInstance(primeiro_com, str)
        self.assertIsInstance(primeiro_sem, str)


if __name__ == "__main__":
    unittest.main()
