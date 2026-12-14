"""
Testes de robustez: tratamento de erros, comandos globais, fallback de modelo
da Groq e envio do PDF pelo WhatsApp. Tudo mockado — nenhuma API real é chamada.
"""
import os
import tempfile
import unittest
from unittest.mock import patch, MagicMock

import run
from app.agent import agent
from app.agent.agent import chat_agent_response, SESSIONS, _disciplinas, _turmas
from app.agent.llm.base import classificar_erro
from app.agent.llm.models import groq_agent, gemini_agent
from app.zap import zapi

PLANO_MOCK = "PLANO DE ESTUDO\n1. OBJETIVOS\nConteúdo simulado."


def _ate_bimestre(phone):
    """Leva a sessão até a escolha do bimestre do aluno 'Paulo Eduardo' (Matemática/1A)."""
    disc = str(_disciplinas().index("MATEMÁTICA") + 1)
    turma = str(_turmas().index("1A") + 1)
    for msg in ["", "2", "1", disc, turma, "1", "Paulo Eduardo"]:
        resp, pdf = chat_agent_response(msg, phone)
    return resp, pdf


@patch("app.agent.agent.get_llm_agent", return_value=MagicMock())
class TestComandosGlobais(unittest.TestCase):
    PHONE = "test_cmd_01"

    def setUp(self):
        SESSIONS.pop(self.PHONE, None)

    def tearDown(self):
        SESSIONS.pop(self.PHONE, None)

    def test_menu_recomeca_mantendo_modelo(self, _):
        chat_agent_response("", self.PHONE)
        chat_agent_response("2", self.PHONE)
        chat_agent_response("1", self.PHONE)  # disciplina
        llm = SESSIONS[self.PHONE]["llm"]
        resp, _ = chat_agent_response("Menu", self.PHONE)
        self.assertIn("consultar alunos", resp)
        self.assertEqual(SESSIONS[self.PHONE]["etapa"], "inicial")
        self.assertIs(SESSIONS[self.PHONE]["llm"], llm)

    def test_sair_encerra_em_qualquer_etapa(self, _):
        chat_agent_response("", self.PHONE)
        chat_agent_response("2", self.PHONE)
        resp, _ = chat_agent_response("sair", self.PHONE)
        self.assertIn("logo", resp.lower())
        self.assertNotIn(self.PHONE, SESSIONS)

    def test_trocar_modelo_volta_para_etapa_anterior(self, _):
        chat_agent_response("", self.PHONE)
        chat_agent_response("2", self.PHONE)
        chat_agent_response("1", self.PHONE)  # confirmando_disciplina
        resp, _ = chat_agent_response("modelo", self.PHONE)
        self.assertIn("Qual modelo", resp)
        resp, _ = chat_agent_response("1", self.PHONE)
        self.assertIn("Modelo alterado", resp)
        self.assertEqual(SESSIONS[self.PHONE]["etapa"], "confirmando_disciplina")

    def test_opcao_invalida_repete_menu(self, _):
        chat_agent_response("", self.PHONE)
        chat_agent_response("2", self.PHONE)
        chat_agent_response("1", self.PHONE)
        resp, _ = chat_agent_response("abc", self.PHONE)
        self.assertIn("inválid", resp.lower())
        self.assertIn("1 - ", resp)  # o menu é mostrado de novo


@patch("app.agent.agent._inserir_links_youtube", side_effect=lambda p, d, b: (p, []))
class TestFalhasNaGeracao(unittest.TestCase):
    PHONE = "test_falha_01"

    def setUp(self):
        SESSIONS.pop(self.PHONE, None)

    def tearDown(self):
        SESSIONS.pop(self.PHONE, None)

    def _llm(self, retorno):
        llm = MagicMock()
        llm.gerar_texto_com_historico.return_value = retorno
        return llm

    def test_falha_do_llm_orienta_usuario_e_permite_repetir(self, _):
        with patch("app.agent.agent.get_llm_agent", return_value=self._llm(agent.ERRO_LLM)):
            resp, pdf = _ate_bimestre(self.PHONE)
            if pdf is None and "escolha o bimestre" in resp:
                resp, pdf = chat_agent_response("1", self.PHONE)
        self.assertIsNone(pdf)
        self.assertIn("menu", resp)
        self.assertIn("modelo", resp)
        self.assertEqual(SESSIONS[self.PHONE]["etapa"], "confirmando_bimestre_plano")

    def test_falha_no_pdf_nao_quebra_conversa(self, _):
        with patch("app.agent.agent.get_llm_agent", return_value=self._llm(PLANO_MOCK)), \
             patch("app.agent.agent.gerar_pdf", side_effect=RuntimeError("falha fpdf")):
            resp, pdf = _ate_bimestre(self.PHONE)
            if pdf is None and "escolha o bimestre" in resp:
                resp, pdf = chat_agent_response("1", self.PHONE)
        self.assertIsNone(pdf)
        self.assertIn("PDF", resp)
        self.assertEqual(SESSIONS[self.PHONE]["etapa"], "confirmando_bimestre_plano")

    def test_excecao_inesperada_devolve_mensagem_amigavel(self, _):
        with patch("app.agent.agent._processar_mensagem", side_effect=KeyError("x")):
            resp, pdf = chat_agent_response("1", self.PHONE)
        self.assertEqual(resp, agent.MSG_ERRO_INTERNO)
        self.assertIsNone(pdf)

    def test_modelo_sem_chave_pede_outro(self, _):
        with patch("app.agent.agent.get_llm_agent", side_effect=ValueError("sem chave")):
            chat_agent_response("", self.PHONE)
            resp, _ = chat_agent_response("1", self.PHONE)
        self.assertIn("não está disponível", resp)
        self.assertEqual(SESSIONS[self.PHONE]["etapa"], "escolher_modelo")


class TestGroqFallback(unittest.TestCase):

    def _agente(self, efeitos, modelo="meta-llama/llama-4-scout-17b-16e-instruct"):
        with patch.dict(os.environ, {"GROQ_MODEL": modelo, "GROQ_API_KEY": "fake"}):
            ag = groq_agent.GroqAgent()
        ag.client = MagicMock()
        ag.client.chat.completions.create.side_effect = efeitos
        return ag

    def _resp(self, texto):
        r = MagicMock()
        r.choices = [MagicMock()]
        r.choices[0].message.content = texto
        return r

    def test_troca_para_modelo_reserva_quando_desativado(self):
        ag = self._agente([
            Exception("Error code: 400 - {'error': {'code': 'model_decommissioned'}}"),
            self._resp("ok"),
        ])
        self.assertEqual(ag.gerar_texto("oi"), "ok")
        self.assertEqual(ag.model, "openai/gpt-oss-120b")

    def test_rate_limit_nao_tenta_outros_modelos(self):
        ag = self._agente([Exception("Error code: 429 - rate_limit_exceeded")])
        self.assertEqual(ag.gerar_texto("oi"), groq_agent.ERRO_LLM)
        self.assertEqual(ag.client.chat.completions.create.call_count, 1)

    def test_modelo_padrao_e_gpt_oss(self):
        with patch.dict(os.environ, {"GROQ_MODEL": "", "GROQ_API_KEY": "fake"}):
            ag = groq_agent.GroqAgent()
        self.assertEqual(ag.model, "openai/gpt-oss-120b")


class TestClassificacaoErrosLLM(unittest.TestCase):
    """Usa as mensagens de erro reais vistas no log do servidor."""

    def test_chave_invalida_groq(self):
        e = Exception("Error code: 401 - {'error': {'message': 'Invalid API Key', "
                      "'type': 'invalid_request_error', 'code': 'invalid_api_key'}}")
        self.assertEqual(classificar_erro(e), "chave")

    def test_gemini_sobrecarregado(self):
        e = Exception("503 UNAVAILABLE. {'error': {'code': 503, 'message': 'This model is "
                      "currently experiencing high demand.', 'status': 'UNAVAILABLE'}}")
        self.assertEqual(classificar_erro(e), "indisponivel")

    def test_limite(self):
        self.assertEqual(classificar_erro(Exception("Error code: 429 - rate_limit_exceeded")), "limite")

    def test_mensagem_chave_invalida_nao_manda_esperar(self):
        llm = MagicMock(nome="Groq", ultimo_erro="chave")
        msg = agent._msg_falha_llm(llm, "1")
        self.assertIn("chave", msg)
        self.assertIn("Groq", msg)
        self.assertNotIn("Aguarde", msg)
        self.assertIn("modelo", msg)

    def test_mensagem_sobrecarga_sugere_repetir(self):
        llm = MagicMock(nome="Gemini", ultimo_erro="indisponivel")
        msg = agent._msg_falha_llm(llm, "2")
        self.assertIn("sobrecarregado", msg)
        self.assertIn("envie *2*", msg)


class TestGeminiRetry(unittest.TestCase):

    def _agente(self, efeitos, reservas=""):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake", "GEMINI_MODEL": "g-principal",
                                     "GEMINI_MODELOS_RESERVA": reservas}):
            ag = gemini_agent.GeminiAgent()
        ag._chamar = MagicMock(side_effect=efeitos)
        return ag

    @patch("app.agent.llm.models.gemini_agent.time.sleep")
    def test_tenta_de_novo_quando_503(self, mock_sleep):
        ag = self._agente([Exception("503 UNAVAILABLE high demand"), "plano ok"])
        self.assertEqual(ag.gerar_texto("x"), "plano ok")
        self.assertIsNone(ag.ultimo_erro)
        mock_sleep.assert_called_once()

    @patch("app.agent.llm.models.gemini_agent.time.sleep")
    def test_usa_modelo_reserva_quando_principal_segue_sobrecarregado(self, _):
        erro = Exception("503 UNAVAILABLE")
        ag = self._agente([erro, erro, erro, "plano reserva"], reservas="g-reserva")
        self.assertEqual(ag.gerar_texto("x"), "plano reserva")
        self.assertEqual(ag._chamar.call_args_list[-1].args[0], "g-reserva")

    @patch("app.agent.llm.models.gemini_agent.time.sleep")
    def test_chave_invalida_nao_repete(self, mock_sleep):
        ag = self._agente([Exception("400 INVALID_ARGUMENT API key not valid")], reservas="g-reserva")
        self.assertEqual(ag.gerar_texto("x"), gemini_agent.ERRO_LLM)
        self.assertEqual(ag.ultimo_erro, "chave")
        self.assertEqual(ag._chamar.call_count, 1)
        mock_sleep.assert_not_called()


class TestWebhookEEnvioPdf(unittest.TestCase):

    def setUp(self):
        self.client = run.app.test_client()

    @patch("run.processar_e_enviar")
    def test_ignora_mensagem_enviada_pelo_bot(self, mock_proc):
        resp = self.client.post("/webhook", json={
            "isGroup": False, "fromMe": True, "phone": "5511", "text": {"message": "1"},
        })
        self.assertEqual(resp.get_json()["response"], "Ignorado")
        mock_proc.assert_not_called()

    @patch("run.time.sleep")
    @patch("run.threading.Thread")
    @patch("run.enviar_whatsapp")
    @patch("run.send_pdf_via_url", return_value=False)
    @patch("run.send_pdf_base64", return_value=False)
    @patch("run.chat_agent_response", return_value=("Plano gerado", "x.pdf"))
    def test_falha_no_envio_do_pdf_avisa_usuario(self, _chat, _b64, _url, mock_zap, _thr, _sl):
        run.processar_e_enviar("5511", "1")
        mensagens = [c.kwargs.get("mensagem") for c in mock_zap.call_args_list]
        self.assertIn(run.MSG_FALHA_PDF, mensagens)

    @patch("run.time.sleep")
    @patch("run.threading.Thread")
    @patch("run.enviar_whatsapp")
    @patch("run.send_pdf_via_url")
    @patch("run.send_pdf_base64", return_value=True)
    @patch("run.chat_agent_response", return_value=("Plano gerado", "x.pdf"))
    def test_envia_pdf_em_base64_sem_depender_da_url(self, _chat, mock_b64, mock_url, mock_zap, _thr, _sl):
        run.processar_e_enviar("5511", "1")
        mock_b64.assert_called_once()
        mock_url.assert_not_called()

    @patch("run.enviar_whatsapp")
    @patch("run.chat_agent_response", side_effect=RuntimeError("boom"))
    def test_erro_no_agente_avisa_usuario(self, _chat, mock_zap):
        run.processar_e_enviar("5511", "1")
        mock_zap.assert_called_once_with("5511", mensagem=agent.MSG_ERRO_INTERNO)

    @patch("app.zap.zapi.requests.post")
    def test_base64_monta_data_uri(self, mock_post):
        mock_post.return_value = MagicMock(status_code=200, text='{"messageId":"1"}',
                                           json=lambda: {"messageId": "1"})
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            f.write(b"%PDF-1.4 teste")
        try:
            self.assertTrue(zapi.send_pdf_base64(f.name, "5511", "legenda"))
        finally:
            os.remove(f.name)
        payload = mock_post.call_args.kwargs["json"]
        self.assertTrue(payload["document"].startswith("data:application/pdf;base64,"))

    @patch("app.zap.zapi.requests.post")
    def test_zapi_erro_http_retorna_false(self, mock_post):
        mock_post.return_value = MagicMock(status_code=400, text='{"error":"x"}')
        self.assertFalse(zapi.send_pdf_via_url("http://x/a.pdf", "5511", ""))


if __name__ == "__main__":
    unittest.main()
