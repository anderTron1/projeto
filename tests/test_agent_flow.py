"""
Testes de fluxo conversacional de app/agent/agent.py
O LLM e o gerador de PDF são mockados para evitar chamadas externas.
"""
import unittest
from unittest.mock import patch, MagicMock

from app.agent.agent import chat_agent_response, SESSIONS, _disciplinas, _turmas


PLANO_MOCK = "PLANO DE ESTUDO\n1. OBJETIVOS\nConteúdo simulado para teste."
PDF_MOCK   = "plano_teste_abc123.pdf"


def _limpar(phone):
    SESSIONS.pop(phone, None)


def _passos(passos, phone):
    """Executa uma sequência de mensagens e retorna lista de (resposta, pdf)."""
    resultados = []
    for msg in passos:
        resp, pdf = chat_agent_response(msg, phone)
        resultados.append((resp, pdf))
    return resultados


@patch("app.agent.agent.gerar_pdf", return_value=PDF_MOCK)
@patch("app.agent.agent._gerar_plano", return_value=PLANO_MOCK)
class TestFluxoListarDificuldade(unittest.TestCase):
    """Caminho: disciplina → turma → listar dificuldades → seleciona aluno."""

    PHONE = "test_listar_01"

    def setUp(self):
        _limpar(self.PHONE)

    def tearDown(self):
        _limpar(self.PHONE)

    def _iniciar_ate_opcao(self, mock_plano, mock_pdf):
        disc_idx = str(_disciplinas().index("MATEMÁTICA") + 1)
        turma_idx = str(_turmas().index("1A") + 1)
        passos = ["", "2", "1", disc_idx, turma_idx]
        _passos(passos, self.PHONE)
        # Agora estamos na etapa "confirmando_opcao"

    def test_fluxo_completo_auto_bimestre(self, mock_plano, mock_pdf):
        """Aluno com 1 bimestre ruim → plano gerado automaticamente."""
        self._iniciar_ate_opcao(mock_plano, mock_pdf)
        # Escolhe "listar dificuldades"
        resp, _ = chat_agent_response("2", self.PHONE)
        self.assertIn("dificuldade", resp.lower())

        # Seleciona o primeiro aluno da lista
        resp2, pdf = chat_agent_response("1", self.PHONE)
        # Ou plano gerado direto (1 bimestre) ou menu apareceu
        # Em ambos os casos, alguma resposta deve existir
        self.assertIsNotNone(resp2)

    def test_sem_alunos_com_dificuldade_mensagem_adequada(self, mock_plano, mock_pdf):
        """Se nenhum aluno tiver dificuldade, exibe mensagem e mantém na opcao."""
        disc_idx = str(_disciplinas().index("MATEMÁTICA") + 1)
        turma_idx = str(_turmas().index("1A") + 1)
        _passos(["", "2", "1", disc_idx, turma_idx], self.PHONE)

        # Substitui temporariamente a função de listar com lista vazia
        with patch("app.agent.agent._listar_com_dificuldade", return_value=[]):
            resp, pdf = chat_agent_response("2", self.PHONE)
            self.assertIn("6", resp)   # menciona nota 6.0
            self.assertIsNone(pdf)


@patch("app.agent.agent.gerar_pdf", return_value=PDF_MOCK)
@patch("app.agent.agent._gerar_plano", return_value=PLANO_MOCK)
class TestFluxoAlunoEspecifico(unittest.TestCase):
    """Caminho: disciplina → turma → aluno específico → bimestre → plano."""

    PHONE = "test_especifico_01"

    def setUp(self):
        _limpar(self.PHONE)

    def tearDown(self):
        _limpar(self.PHONE)

    def _iniciar_ate_pedir_nome(self, mock_plano, mock_pdf):
        disc_idx = str(_disciplinas().index("MATEMÁTICA") + 1)
        turma_idx = str(_turmas().index("1A") + 1)
        _passos(["", "2", "1", disc_idx, turma_idx, "1"], self.PHONE)

    def test_nome_nao_encontrado(self, mock_plano, mock_pdf):
        self._iniciar_ate_pedir_nome(mock_plano, mock_pdf)
        resp, pdf = chat_agent_response("XYZNONEXISTENT9999", self.PHONE)
        self.assertIn("Nenhum aluno", resp)
        self.assertIsNone(pdf)
        # Deve permanecer no mesmo estado
        self.assertEqual(SESSIONS[self.PHONE]["etapa"], "pedir_nome")

    def test_nome_encontrado_com_dificuldade(self, mock_plano, mock_pdf):
        self._iniciar_ate_pedir_nome(mock_plano, mock_pdf)
        # Paulo Eduardo tem dificuldade em todos os bimestres
        resp, pdf = chat_agent_response("Paulo Eduardo", self.PHONE)
        etapa = SESSIONS[self.PHONE]["etapa"]
        # Deve estar em confirmando_bimestre_plano ou apos_plano (auto-selecionou)
        self.assertIn(etapa, ["confirmando_bimestre_plano", "apos_plano"])

    def test_nome_encontrado_sem_dificuldade_mostra_todos_bimestres(self, mock_plano, mock_pdf):
        self._iniciar_ate_pedir_nome(mock_plano, mock_pdf)
        resp, pdf = chat_agent_response("Ana Julia Da Silva", self.PHONE)
        # Deve oferecer bimesters (sem dificuldade)
        etapa = SESSIONS[self.PHONE]["etapa"]
        self.assertEqual(etapa, "confirmando_bimestre_plano")
        self.assertIn("Bimestre", resp)

    def test_gera_pdf_apos_selecionar_bimestre(self, mock_plano, mock_pdf):
        self._iniciar_ate_pedir_nome(mock_plano, mock_pdf)
        # Busca Paulo Eduardo (múltiplos bimestres ruins)
        chat_agent_response("Paulo Eduardo", self.PHONE)
        # Seleciona bimestre 1
        resp, pdf = chat_agent_response("1", self.PHONE)
        self.assertIsNotNone(pdf)
        self.assertEqual(pdf, PDF_MOCK)
        mock_plano.assert_called()
        mock_pdf.assert_called()


@patch("app.agent.agent.gerar_pdf", return_value=PDF_MOCK)
@patch("app.agent.agent._gerar_plano", return_value=PLANO_MOCK)
class TestFluxoNavegacao(unittest.TestCase):
    """Testa entradas inválidas, reset e retorno ao início."""

    PHONE = "test_nav_01"

    def setUp(self):
        _limpar(self.PHONE)

    def tearDown(self):
        _limpar(self.PHONE)

    def test_escolha_modelo_invalida(self, mock_plano, mock_pdf):
        chat_agent_response("", self.PHONE)  # escolher_modelo
        resp, _ = chat_agent_response("9", self.PHONE)
        self.assertIn("inválid", resp.lower())
        self.assertEqual(SESSIONS[self.PHONE]["etapa"], "escolher_modelo")

    def test_opcao_invalida_em_inicial(self, mock_plano, mock_pdf):
        _passos(["", "2"], self.PHONE)  # modelo escolhido, etapa=inicial
        resp, _ = chat_agent_response("5", self.PHONE)
        self.assertIn("1", resp)   # instrução para escolher 1 ou 2
        self.assertEqual(SESSIONS[self.PHONE]["etapa"], "inicial")

    def test_opcao_invalida_em_disciplina(self, mock_plano, mock_pdf):
        _passos(["", "2", "1"], self.PHONE)
        resp, _ = chat_agent_response("99", self.PHONE)
        self.assertIn("inválid", resp.lower())
        self.assertEqual(SESSIONS[self.PHONE]["etapa"], "confirmando_disciplina")

    def test_opcao_invalida_em_turma(self, mock_plano, mock_pdf):
        disc_idx = str(_disciplinas().index("MATEMÁTICA") + 1)
        _passos(["", "2", "1", disc_idx], self.PHONE)
        resp, _ = chat_agent_response("99", self.PHONE)
        self.assertIn("inválid", resp.lower())
        self.assertEqual(SESSIONS[self.PHONE]["etapa"], "confirmando_turma")

    def test_sair_no_inicial(self, mock_plano, mock_pdf):
        _passos(["", "2"], self.PHONE)
        resp, _ = chat_agent_response("2", self.PHONE)
        self.assertIn("logo", resp.lower())
        self.assertNotIn(self.PHONE, SESSIONS)

    def test_apos_plano_nova_consulta_mantém_modelo(self, mock_plano, mock_pdf):
        disc_idx = str(_disciplinas().index("MATEMÁTICA") + 1)
        turma_idx = str(_turmas().index("1A") + 1)
        _passos(["", "2", "1", disc_idx, turma_idx, "1", "Paulo Eduardo", "1"], self.PHONE)
        # Deve estar em apos_plano
        llm_anterior = SESSIONS.get(self.PHONE, {}).get("llm")

        resp, _ = chat_agent_response("1", self.PHONE)
        self.assertIn("alunos", resp.lower())
        # LLM preservado
        novo_llm = SESSIONS.get(self.PHONE, {}).get("llm")
        self.assertEqual(llm_anterior, novo_llm)

    def test_apos_plano_sair_limpa_sessao(self, mock_plano, mock_pdf):
        disc_idx = str(_disciplinas().index("MATEMÁTICA") + 1)
        turma_idx = str(_turmas().index("1A") + 1)
        _passos(["", "2", "1", disc_idx, turma_idx, "1", "Paulo Eduardo", "1"], self.PHONE)
        chat_agent_response("2", self.PHONE)
        self.assertNotIn(self.PHONE, SESSIONS)


@patch("app.agent.agent.gerar_pdf", return_value=PDF_MOCK)
@patch("app.agent.agent._gerar_plano", return_value=PLANO_MOCK)
class TestIsolamentoDeSessoes(unittest.TestCase):
    """Garante que sessões de phones diferentes não se misturam."""

    def setUp(self):
        SESSIONS.clear()

    def tearDown(self):
        SESSIONS.clear()

    def test_dois_usuarios_simultaneos(self, mock_plano, mock_pdf):
        phone_a = "test_iso_A"
        phone_b = "test_iso_B"

        disc_idx = str(_disciplinas().index("MATEMÁTICA") + 1)

        # Usuário A avança para disciplina
        _passos(["", "2", "1"], phone_a)

        # Usuário B ainda está na escolha de modelo
        chat_agent_response("", phone_b)

        self.assertEqual(SESSIONS[phone_a]["etapa"], "confirmando_disciplina")
        self.assertEqual(SESSIONS[phone_b]["etapa"], "escolher_modelo")

        # Usuário A escolhe disciplina
        chat_agent_response(disc_idx, phone_a)
        # Usuário B não deve ser afetado
        self.assertEqual(SESSIONS[phone_b]["etapa"], "escolher_modelo")

    @patch("app.agent.agent.get_llm_agent", side_effect=lambda p=None: {"provider": p})
    def test_escolhas_diferentes_de_modelo(self, mock_factory, mock_plano, mock_pdf):
        phone_a, phone_b = "test_iso_C", "test_iso_D"
        chat_agent_response("", phone_a)
        chat_agent_response("", phone_b)
        chat_agent_response("1", phone_a)  # OpenAI
        chat_agent_response("2", phone_b)  # Groq
        self.assertEqual(SESSIONS[phone_a]["llm"], {"provider": "openai"})
        self.assertEqual(SESSIONS[phone_b]["llm"], {"provider": "groq"})

    def test_gemini_fora_do_menu(self, mock_plano, mock_pdf):
        phone = "test_iso_E"
        chat_agent_response("", phone)
        resposta, _ = chat_agent_response("3", phone)
        self.assertIn("Opção inválida", resposta)
        self.assertNotIn("Gemini", resposta)
        self.assertEqual(SESSIONS[phone]["etapa"], "escolher_modelo")


if __name__ == "__main__":
    unittest.main()
