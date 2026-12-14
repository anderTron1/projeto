"""
Integração: Flask API (/api/chat, /api/chat/reset, /, /webhook)

Usa o test client do Flask — sem servidor real, sem WhatsApp.
O LLM é mockado; todo o resto (agente, RAG, PDF) é real.
"""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from run import app
from app.agent.agent import SESSIONS

PLANO_FAKE = "PLANO DE ESTUDO\n1. OBJETIVOS\nConteúdo para integração."
PDF_MOCK = "plano_integ_test.pdf"


class TestRotaIndex(unittest.TestCase):
    """GET / deve servir a interface de chat."""

    def setUp(self):
        self.client = app.test_client()

    def test_retorna_200(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)

    def test_conteudo_html(self):
        resp = self.client.get("/")
        self.assertIn(b"html", resp.data.lower())

    def test_contem_interface_de_chat(self):
        resp = self.client.get("/")
        # A página deve mencionar o assistente
        self.assertIn(b"Assistente", resp.data)


class TestApiChatInicio(unittest.TestCase):
    """POST /api/chat — primeiras mensagens de uma sessão."""

    SESSION_ID = "flask_integ_01"

    def setUp(self):
        self.client = app.test_client()
        SESSIONS.pop(self.SESSION_ID, None)

    def tearDown(self):
        SESSIONS.pop(self.SESSION_ID, None)

    def _post(self, mensagem):
        return self.client.post(
            "/api/chat",
            data=json.dumps({"message": mensagem, "session_id": self.SESSION_ID}),
            content_type="application/json",
        )

    def test_retorna_200(self):
        resp = self._post("")
        self.assertEqual(resp.status_code, 200)

    def test_resposta_e_json(self):
        resp = self._post("")
        data = json.loads(resp.data)
        self.assertIn("response", data)

    def test_mensagem_inicial_oferece_modelos(self):
        resp = self._post("")
        data = json.loads(resp.data)
        self.assertIn("modelo", data["response"].lower())

    def test_pdf_url_none_no_inicio(self):
        resp = self._post("")
        data = json.loads(resp.data)
        self.assertIsNone(data.get("pdf_url"))

    def test_escolha_modelo_invalida_retorna_erro(self):
        self._post("")  # inicia sessão (etapa: escolher_modelo)
        resp = self._post("9")
        data = json.loads(resp.data)
        self.assertIn("inválid", data["response"].lower())

    def test_escolha_modelo_valida_avanca(self):
        self._post("")
        resp = self._post("2")  # Groq
        data = json.loads(resp.data)
        self.assertIn("alunos", data["response"].lower())

    def test_sessao_mantida_entre_requests(self):
        self._post("")          # escolher_modelo
        self._post("2")         # modelo escolhido → inicial
        resp = self._post("1")  # Sim → confirmando_disciplina
        data = json.loads(resp.data)
        self.assertIn("disciplina", data["response"].lower())


class TestApiChatReset(unittest.TestCase):
    """POST /api/chat/reset deve limpar a sessão."""

    SESSION_ID = "flask_integ_reset"

    def setUp(self):
        self.client = app.test_client()
        SESSIONS.pop(self.SESSION_ID, None)

    def tearDown(self):
        SESSIONS.pop(self.SESSION_ID, None)

    def _post_chat(self, msg):
        return self.client.post(
            "/api/chat",
            data=json.dumps({"message": msg, "session_id": self.SESSION_ID}),
            content_type="application/json",
        )

    def _reset(self):
        return self.client.post(
            "/api/chat/reset",
            data=json.dumps({"session_id": self.SESSION_ID}),
            content_type="application/json",
        )

    def test_reset_retorna_200(self):
        resp = self._reset()
        self.assertEqual(resp.status_code, 200)

    def test_reset_limpa_sessao(self):
        self._post_chat("")  # cria sessão
        self.assertIn(self.SESSION_ID, SESSIONS)
        self._reset()
        self.assertNotIn(self.SESSION_ID, SESSIONS)

    def test_apos_reset_nova_sessao_reinicia(self):
        self._post_chat("")
        self._post_chat("2")  # avança para inicial
        self._reset()
        resp = self._post_chat("")
        data = json.loads(resp.data)
        # Deve oferecer escolha de modelo novamente
        self.assertIn("modelo", data["response"].lower())

    def test_reset_sessao_inexistente_nao_quebra(self):
        resp = self._reset()
        self.assertEqual(resp.status_code, 200)


class TestApiChatFluxoCompleto(unittest.TestCase):
    """
    Testa o fluxo completo via HTTP: início → disciplina → turma →
    listar dificuldades → seleciona aluno → plano gerado.
    LLM mockado; RAG e PDF são reais.
    """

    SESSION_ID = "flask_integ_fluxo"

    def setUp(self):
        self.client = app.test_client()
        SESSIONS.pop(self.SESSION_ID, None)

    def tearDown(self):
        SESSIONS.pop(self.SESSION_ID, None)
        # Remove PDFs gerados pelo teste
        for pdf in Path("static/pdfs").glob("plano_aula_*.pdf"):
            try:
                pdf.unlink()
            except Exception:
                pass

    def _post(self, msg):
        resp = self.client.post(
            "/api/chat",
            data=json.dumps({"message": msg, "session_id": self.SESSION_ID}),
            content_type="application/json",
        )
        return json.loads(resp.data)

    @patch("app.agent.agent._gerar_plano", return_value=PLANO_FAKE)
    def test_fluxo_ate_listar_dificuldades(self, mock_plano):
        from app.agent.agent import _disciplinas, _turmas
        disc_idx = str(_disciplinas().index("MATEMÁTICA") + 1)
        turma_idx = str(_turmas().index("1A") + 1)

        self._post("")        # escolher modelo
        self._post("2")       # Groq
        self._post("1")       # Sim
        self._post(disc_idx)  # Matemática
        self._post(turma_idx) # 1A
        data = self._post("2")  # listar dificuldade

        self.assertIn("dificuldade", data["response"].lower())
        self.assertIsNone(data.get("pdf_url"))

    @patch("app.agent.agent._gerar_plano", return_value=PLANO_FAKE)
    def test_pdf_url_retornado_quando_plano_gerado(self, mock_plano):
        from app.agent.agent import _disciplinas, _turmas
        disc_idx = str(_disciplinas().index("MATEMÁTICA") + 1)
        turma_idx = str(_turmas().index("1A") + 1)

        self._post("")
        self._post("2")
        self._post("1")
        self._post(disc_idx)
        self._post(turma_idx)
        self._post("2")        # listar dificuldades
        data = self._post("1") # seleciona 1º aluno

        # Pode ter gerado o plano direto (1 bimestre) ou pedido escolha
        etapa = SESSIONS.get(self.SESSION_ID, {}).get("etapa")
        if etapa == "apos_plano":
            # Plano gerado: pdf_url deve estar presente
            self.assertIsNotNone(data.get("pdf_url"))
            self.assertTrue(data["pdf_url"].startswith("/static/pdfs/"))
        else:
            # Pediu confirmação de bimestre - avança
            data2 = self._post("1")
            if SESSIONS.get(self.SESSION_ID, {}).get("etapa") == "apos_plano":
                self.assertIsNotNone(data2.get("pdf_url"))

    @patch("app.agent.agent._gerar_plano", return_value=PLANO_FAKE)
    def test_pdf_arquivo_criado_em_disco(self, mock_plano):
        """Quando o plano é gerado, um arquivo PDF real deve existir em disco."""
        from app.agent.agent import _disciplinas, _turmas
        disc_idx = str(_disciplinas().index("MATEMÁTICA") + 1)
        turma_idx = str(_turmas().index("1A") + 1)

        self._post("")
        self._post("2")
        self._post("1")
        self._post(disc_idx)
        self._post(turma_idx)
        self._post("1")           # aluno específico
        self._post("Paulo Eduardo")  # tem múltiplos bimestres ruins
        data = self._post("1")    # seleciona bimestre 1

        etapa = SESSIONS.get(self.SESSION_ID, {}).get("etapa")
        if etapa == "apos_plano" and data.get("pdf_url"):
            nome_pdf = data["pdf_url"].split("/")[-1]
            caminho = Path("static/pdfs") / nome_pdf
            self.assertTrue(caminho.exists(), f"PDF não encontrado em disco: {caminho}")
            self.assertGreater(caminho.stat().st_size, 0)


class TestWebhookWhatsapp(unittest.TestCase):
    """
    Testa o endpoint /webhook (Z-API) sem enviar mensagens reais.
    O processamento em thread é verificado estruturalmente.
    """

    def setUp(self):
        self.client = app.test_client()

    def _post_webhook(self, payload):
        return self.client.post(
            "/webhook",
            data=json.dumps(payload),
            content_type="application/json",
        )

    def test_ignora_mensagem_de_grupo(self):
        resp = self._post_webhook({
            "isGroup": True,
            "phone": "5511999999999",
            "text": {"message": "oi"}
        })
        data = json.loads(resp.data)
        self.assertEqual(data["response"], "Ignorado")

    def test_rejeita_sem_numero(self):
        resp = self._post_webhook({
            "isGroup": False,
            "text": {"message": "oi"}
        })
        data = json.loads(resp.data)
        self.assertIn("erro", data["status"])

    def test_rejeita_sem_mensagem(self):
        resp = self._post_webhook({
            "isGroup": False,
            "phone": "5511999999999",
        })
        data = json.loads(resp.data)
        self.assertIn("erro", data["status"])

    @patch("run.processar_e_enviar")  # não envia nada de verdade pela Z-API
    def test_aceita_mensagem_valida(self, _mock_proc):
        resp = self._post_webhook({
            "isGroup": False,
            "phone": "5511999999999",
            "text": {"message": "oi"}
        })
        self.assertEqual(resp.status_code, 200)
        data = json.loads(resp.data)
        self.assertEqual(data["status"], "processando")

    def test_sessoes_web_e_whatsapp_isoladas(self):
        """
        Uma sessão do WhatsApp (número real) não deve interferir
        com a sessão da interface web.
        """
        from app.agent.agent import _disciplinas, _turmas
        phone_zap = "5511888887777"
        session_web = "web_integ_isolamento"

        SESSIONS.pop(phone_zap, None)
        SESSIONS.pop(session_web, None)

        try:
            # Web avança para disciplina
            self.client.post(
                "/api/chat",
                data=json.dumps({"message": "", "session_id": session_web}),
                content_type="application/json",
            )
            self.client.post(
                "/api/chat",
                data=json.dumps({"message": "2", "session_id": session_web}),
                content_type="application/json",
            )

            # WhatsApp ainda não tem sessão
            self.assertNotIn(phone_zap, SESSIONS)

            # Etapa web não foi afetada
            etapa_web = SESSIONS.get(session_web, {}).get("etapa")
            self.assertEqual(etapa_web, "inicial")
        finally:
            SESSIONS.pop(phone_zap, None)
            SESSIONS.pop(session_web, None)


if __name__ == "__main__":
    unittest.main()
