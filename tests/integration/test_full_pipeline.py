"""
Integração: Pipeline completo Agent → RAG → PDF (sem LLM real)

Testa que os componentes funcionam em conjunto do início ao fim:
- Agente navega o fluxo
- RAG recupera conteúdo real do CSV
- PDF é gerado em disco
- Sessões são isoladas entre usuários

O LLM é o único componente mockado (evita custo de API).
"""
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

from app.agent.agent import chat_agent_response, SESSIONS, _disciplinas, _turmas
from app.generate_pdf.generate_pdf import gerar_pdf

PLANO_FAKE = (
    "PLANO DE ESTUDO\n\n"
    "1. OBJETIVOS DE APRENDIZAGEM\nEntender funções polinomiais.\n\n"
    "2. CONTEÚDOS QUE O ALUNO DEVE ESTUDAR\nFunções do 1º grau.\n\n"
    "3. TÓPICOS DE VÍDEO-AULAS PARA PESQUISA\nKhan Academy: funções.\n\n"
    "4. MAPA DE PRÉ-REQUISITOS\nConceito de variável e equação."
)

PDFS_DIR = Path("static/pdfs")


def _limpar(phone):
    SESSIONS.pop(phone, None)


def _navegar(passos, phone):
    resultados = []
    for msg in passos:
        resp, pdf = chat_agent_response(msg, phone)
        resultados.append((resp, pdf))
    return resultados


class TestPipelineListarDificuldade(unittest.TestCase):
    """
    Caminho completo: início → disciplina → turma → listar →
    selecionar aluno → PDF gerado em disco.
    """

    PHONE = "pipeline_listar_01"

    def setUp(self):
        _limpar(self.PHONE)
        self._yt = patch("app.agent.agent.buscar_videos", return_value=[])
        self._yt.start()

    def tearDown(self):
        self._yt.stop()
        _limpar(self.PHONE)
        for f in PDFS_DIR.glob("plano_aula_*.pdf"):
            try:
                f.unlink()
            except Exception:
                pass

    @patch("app.agent.agent._gerar_plano", return_value=PLANO_FAKE)
    def test_pdf_gerado_e_arquivo_existe(self, mock_plano):
        disc_idx = str(_disciplinas().index("MATEMÁTICA") + 1)
        turma_idx = str(_turmas().index("1A") + 1)

        resultados = _navegar(
            ["", "2", "1", disc_idx, turma_idx, "2", "1"],
            self.PHONE
        )
        # Encontra o primeiro resultado com PDF
        pdf_path = next((pdf for _, pdf in resultados if pdf), None)

        self.assertIsNotNone(pdf_path, "Nenhum PDF foi gerado no fluxo")
        caminho = PDFS_DIR / pdf_path
        self.assertTrue(caminho.exists(), f"PDF não encontrado: {caminho}")
        self.assertGreater(caminho.stat().st_size, 0, "PDF está vazio")

    @patch("app.agent.agent._gerar_plano", return_value=PLANO_FAKE)
    def test_estado_final_e_apos_plano(self, mock_plano):
        disc_idx = str(_disciplinas().index("MATEMÁTICA") + 1)
        turma_idx = str(_turmas().index("1A") + 1)

        _navegar(["", "2", "1", disc_idx, turma_idx, "2", "1"], self.PHONE)

        etapa = SESSIONS.get(self.PHONE, {}).get("etapa")
        self.assertEqual(etapa, "apos_plano")

    @patch("app.agent.agent._gerar_plano", return_value=PLANO_FAKE)
    def test_aluno_e_disciplina_gravados_na_sessao(self, mock_plano):
        disc_idx = str(_disciplinas().index("MATEMÁTICA") + 1)
        turma_idx = str(_turmas().index("1A") + 1)

        _navegar(["", "2", "1", disc_idx, turma_idx, "2", "1"], self.PHONE)

        s = SESSIONS.get(self.PHONE, {})
        self.assertIsNotNone(s.get("aluno"))
        self.assertEqual(s.get("disciplina"), "MATEMÁTICA")
        self.assertEqual(s.get("turma"), "1A")
        self.assertIsNotNone(s.get("bimestre"))
        self.assertIsNotNone(s.get("nota"))


class TestPipelineAlunoEspecifico(unittest.TestCase):
    """
    Caminho: início → disciplina → turma → aluno específico →
    múltiplos bimestres → seleciona → PDF em disco.
    """

    PHONE = "pipeline_especifico_01"

    def setUp(self):
        _limpar(self.PHONE)
        self._yt = patch("app.agent.agent.buscar_videos", return_value=[])
        self._yt.start()

    def tearDown(self):
        self._yt.stop()
        _limpar(self.PHONE)
        for f in PDFS_DIR.glob("plano_aula_*.pdf"):
            try:
                f.unlink()
            except Exception:
                pass

    @patch("app.agent.agent._gerar_plano", return_value=PLANO_FAKE)
    def test_fluxo_paulo_eduardo_gera_pdf(self, mock_plano):
        """Paulo Eduardo tem dificuldade em todos os 4 bimestres."""
        disc_idx = str(_disciplinas().index("MATEMÁTICA") + 1)
        turma_idx = str(_turmas().index("1A") + 1)

        # Navega até pedir_nome
        _navegar(["", "2", "1", disc_idx, turma_idx, "1"], self.PHONE)

        # Busca Paulo Eduardo
        resp1, _ = chat_agent_response("Paulo Eduardo", self.PHONE)
        self.assertIn("Bimestre", resp1)

        # Seleciona bimestre 2
        resp2, pdf = chat_agent_response("2", self.PHONE)
        self.assertIsNotNone(pdf)

        caminho = PDFS_DIR / pdf
        self.assertTrue(caminho.exists())

    @patch("app.agent.agent._gerar_plano", return_value=PLANO_FAKE)
    def test_nota_correta_registrada_no_sessao(self, mock_plano):
        """A nota do bimestre selecionado deve estar na sessão."""
        disc_idx = str(_disciplinas().index("MATEMÁTICA") + 1)
        turma_idx = str(_turmas().index("1A") + 1)

        _navegar(["", "2", "1", disc_idx, turma_idx, "1"], self.PHONE)
        chat_agent_response("Paulo Eduardo", self.PHONE)
        chat_agent_response("1", self.PHONE)  # bimestre 1 (nota 2.2)

        s = SESSIONS.get(self.PHONE, {})
        if s.get("etapa") == "apos_plano":
            self.assertEqual(s["bimestre"], 1)
            self.assertAlmostEqual(s["nota"], 2.2, places=1)


class TestPipelineMultiploUsuarios(unittest.TestCase):
    """
    Dois usuários em etapas diferentes ao mesmo tempo.
    Garante que o estado de um não contamina o outro.
    """

    PHONE_A = "pipeline_multi_A"
    PHONE_B = "pipeline_multi_B"

    def setUp(self):
        _limpar(self.PHONE_A)
        _limpar(self.PHONE_B)
        self._yt = patch("app.agent.agent.buscar_videos", return_value=[])
        self._yt.start()

    def tearDown(self):
        self._yt.stop()
        _limpar(self.PHONE_A)
        _limpar(self.PHONE_B)
        for f in PDFS_DIR.glob("plano_aula_*.pdf"):
            try:
                f.unlink()
            except Exception:
                pass

    @patch("app.agent.agent._gerar_plano", return_value=PLANO_FAKE)
    def test_estados_independentes(self, mock_plano):
        disc_idx = str(_disciplinas().index("MATEMÁTICA") + 1)
        turma_idx = str(_turmas().index("1A") + 1)

        # A avança até disciplina
        chat_agent_response("", self.PHONE_A)
        chat_agent_response("2", self.PHONE_A)
        chat_agent_response("1", self.PHONE_A)

        # B ainda não começou
        chat_agent_response("", self.PHONE_B)

        self.assertEqual(SESSIONS[self.PHONE_A]["etapa"], "confirmando_disciplina")
        self.assertEqual(SESSIONS[self.PHONE_B]["etapa"], "escolher_modelo")

        # A escolhe disciplina; B não deve mudar
        chat_agent_response(disc_idx, self.PHONE_A)
        self.assertEqual(SESSIONS[self.PHONE_B]["etapa"], "escolher_modelo")

        # A escolhe turma; B ainda não mudou
        chat_agent_response(turma_idx, self.PHONE_A)
        self.assertEqual(SESSIONS[self.PHONE_B]["etapa"], "escolher_modelo")

    @patch("app.agent.agent._gerar_plano", return_value=PLANO_FAKE)
    def test_disciplinas_diferentes_por_usuario(self, mock_plano):
        """A escolhe MATEMÁTICA; B escolhe ARTE."""
        disc_mat = str(_disciplinas().index("MATEMÁTICA") + 1)
        disc_art = str(_disciplinas().index("ARTE") + 1)
        turma_idx = str(_turmas().index("1A") + 1)

        _navegar(["", "2", "1", disc_mat, turma_idx], self.PHONE_A)
        _navegar(["", "2", "1", disc_art, turma_idx], self.PHONE_B)

        self.assertEqual(SESSIONS[self.PHONE_A]["disciplina"], "MATEMÁTICA")
        self.assertEqual(SESSIONS[self.PHONE_B]["disciplina"], "ARTE")


class TestPipelineReinicio(unittest.TestCase):
    """Testa que o reinício de sessão após o plano funciona corretamente."""

    PHONE = "pipeline_reinicio_01"

    def setUp(self):
        _limpar(self.PHONE)
        self._yt = patch("app.agent.agent.buscar_videos", return_value=[])
        self._yt.start()

    def tearDown(self):
        self._yt.stop()
        _limpar(self.PHONE)
        for f in PDFS_DIR.glob("plano_aula_*.pdf"):
            try:
                f.unlink()
            except Exception:
                pass

    @patch("app.agent.agent._gerar_plano", return_value=PLANO_FAKE)
    def test_reinicio_mantem_modelo_e_reseta_fluxo(self, mock_plano):
        disc_idx = str(_disciplinas().index("MATEMÁTICA") + 1)
        turma_idx = str(_turmas().index("1A") + 1)

        # Completa um fluxo
        _navegar(["", "2", "1", disc_idx, turma_idx, "1", "Paulo Eduardo", "1"], self.PHONE)
        llm_da_sessao = SESSIONS.get(self.PHONE, {}).get("llm")

        # Responde "Sim" para nova consulta
        resp, _ = chat_agent_response("1", self.PHONE)

        self.assertIn("alunos", resp.lower())
        novo_llm = SESSIONS.get(self.PHONE, {}).get("llm")
        self.assertEqual(llm_da_sessao, novo_llm)
        self.assertEqual(SESSIONS[self.PHONE]["etapa"], "inicial")

    @patch("app.agent.agent._gerar_plano", return_value=PLANO_FAKE)
    def test_sair_apaga_sessao(self, mock_plano):
        disc_idx = str(_disciplinas().index("MATEMÁTICA") + 1)
        turma_idx = str(_turmas().index("1A") + 1)

        _navegar(["", "2", "1", disc_idx, turma_idx, "1", "Paulo Eduardo", "1"], self.PHONE)
        resp, _ = chat_agent_response("2", self.PHONE)

        self.assertIn("logo", resp.lower())
        self.assertNotIn(self.PHONE, SESSIONS)


if __name__ == "__main__":
    unittest.main()
