"""
Testes unitários para app/agent/youtube_search.py e _inserir_links_youtube.

A chamada HTTP à YouTube API é sempre mockada — nenhum teste faz
requisição real à internet.
"""
import unittest
from unittest.mock import patch, MagicMock
from requests.exceptions import HTTPError

from app.agent.youtube_search import buscar_videos
from app.agent.agent import _inserir_links_youtube

# ── Dados de apoio ─────────────────────────────────────────────────────────────

PLANO_COM_SEC3 = (
    "PLANO DE ESTUDO\n\n"
    "1. OBJETIVOS DE APRENDIZAGEM\nEntender funções polinomiais.\n\n"
    "2. CONTEÚDOS QUE O ALUNO DEVE ESTUDAR\nFunções do 1º grau.\n\n"
    "3. TÓPICOS DE VÍDEO-AULAS PARA PESQUISA\n"
    "Khan Academy: funções\n"
    "equações lineares básicas\n\n"
    "4. MAPA DE PRÉ-REQUISITOS\nConceito de variável e equação."
)

PLANO_SEM_SEC3 = (
    "PLANO DE ESTUDO\n\n"
    "1. OBJETIVOS DE APRENDIZAGEM\nEntender álgebra.\n\n"
    "2. CONTEÚDOS QUE O ALUNO DEVE ESTUDAR\nMonomios e polinômios."
)

VIDEOS_FAKE = [
    {"titulo": "Funções do 1º Grau", "canal": "Khan Academy", "url": "https://youtube.com/watch?v=aaa111"},
    {"titulo": "Equações Lineares",   "canal": "Matemática Rio", "url": "https://youtube.com/watch?v=bbb222"},
]

def _item_yt(video_id, title, channel):
    """Monta um item no formato retornado pela YouTube Data API v3."""
    return {
        "id": {"videoId": video_id},
        "snippet": {"title": title, "channelTitle": channel},
    }

def _mock_resp(items):
    m = MagicMock()
    m.json.return_value = {"items": items}
    m.raise_for_status.return_value = None
    return m


# ══════════════════════════════════════════════════════════════════════════════
# buscar_videos
# ══════════════════════════════════════════════════════════════════════════════

class TestBuscarVideos(unittest.TestCase):

    @patch("app.agent.youtube_search.os.getenv", return_value="CHAVE_FAKE")
    @patch("app.agent.youtube_search.requests.get")
    def test_retorna_lista_de_videos(self, mock_get, _):
        mock_get.return_value = _mock_resp([
            _item_yt("abc123", "Aula de Funções", "Khan Academy"),
            _item_yt("xyz789", "Equações Lineares", "Matemática Rio"),
        ])
        resultado = buscar_videos("funções matemática aula")
        self.assertEqual(len(resultado), 2)
        self.assertEqual(resultado[0]["titulo"], "Aula de Funções")
        self.assertEqual(resultado[0]["canal"], "Khan Academy")
        self.assertEqual(resultado[0]["url"], "https://www.youtube.com/watch?v=abc123")

    @patch("app.agent.youtube_search.os.getenv", return_value="CHAVE_FAKE")
    @patch("app.agent.youtube_search.requests.get")
    def test_url_tem_formato_correto(self, mock_get, _):
        mock_get.return_value = _mock_resp([_item_yt("vid001", "Título", "Canal")])
        resultado = buscar_videos("query")
        self.assertTrue(resultado[0]["url"].startswith("https://www.youtube.com/watch?v="))

    @patch("app.agent.youtube_search.os.getenv", return_value="")
    def test_retorna_vazio_sem_api_key(self, _):
        resultado = buscar_videos("qualquer query")
        self.assertEqual(resultado, [])

    @patch("app.agent.youtube_search.os.getenv", return_value="CHAVE_FAKE")
    @patch("app.agent.youtube_search.requests.get")
    def test_retorna_vazio_em_http_error(self, mock_get, _):
        mock_get.return_value.raise_for_status.side_effect = HTTPError("403")
        resultado = buscar_videos("query")
        self.assertEqual(resultado, [])

    @patch("app.agent.youtube_search.os.getenv", return_value="CHAVE_FAKE")
    @patch("app.agent.youtube_search.requests.get", side_effect=Exception("timeout"))
    def test_retorna_vazio_em_excecao_generica(self, _, __):
        resultado = buscar_videos("query")
        self.assertEqual(resultado, [])

    @patch("app.agent.youtube_search.os.getenv", return_value="CHAVE_FAKE")
    @patch("app.agent.youtube_search.requests.get")
    def test_retorna_vazio_quando_items_vazio(self, mock_get, _):
        mock_get.return_value = _mock_resp([])
        resultado = buscar_videos("query")
        self.assertEqual(resultado, [])

    @patch("app.agent.youtube_search.os.getenv", return_value="CHAVE_FAKE")
    @patch("app.agent.youtube_search.requests.get")
    def test_max_results_enviado_na_requisicao(self, mock_get, _):
        mock_get.return_value = _mock_resp([])
        buscar_videos("query", max_results=5)
        _, kwargs = mock_get.call_args
        self.assertEqual(mock_get.call_args[1]["params"]["maxResults"], 5)

    @patch("app.agent.youtube_search.os.getenv", return_value="CHAVE_FAKE")
    @patch("app.agent.youtube_search.requests.get")
    def test_relevance_language_e_pt(self, mock_get, _):
        mock_get.return_value = _mock_resp([])
        buscar_videos("query")
        params = mock_get.call_args[1]["params"]
        self.assertEqual(params["relevanceLanguage"], "pt")


# ══════════════════════════════════════════════════════════════════════════════
# _inserir_links_youtube
# ══════════════════════════════════════════════════════════════════════════════

class TestInserirLinksYoutube(unittest.TestCase):

    @patch("app.agent.agent.buscar_videos", return_value=VIDEOS_FAKE)
    def test_substitui_secao_3_pelos_links(self, _):
        novo_plano, videos = _inserir_links_youtube(PLANO_COM_SEC3, "MATEMÁTICA", 1)
        self.assertIn("Funções do 1º Grau", novo_plano)
        self.assertIn("https://youtube.com/watch?v=aaa111", novo_plano)
        self.assertIn("Khan Academy", novo_plano)

    @patch("app.agent.agent.buscar_videos", return_value=VIDEOS_FAKE)
    def test_retorna_lista_de_videos(self, _):
        _, videos = _inserir_links_youtube(PLANO_COM_SEC3, "MATEMÁTICA", 1)
        self.assertEqual(len(videos), 2)
        self.assertEqual(videos[0]["titulo"], "Funções do 1º Grau")

    @patch("app.agent.agent.buscar_videos", return_value=[])
    def test_retorna_plano_inalterado_sem_secao_3(self, _):
        novo_plano, videos = _inserir_links_youtube(PLANO_SEM_SEC3, "MATEMÁTICA", 1)
        self.assertEqual(novo_plano, PLANO_SEM_SEC3)
        self.assertEqual(videos, [])

    @patch("app.agent.agent.buscar_videos", return_value=VIDEOS_FAKE)
    def test_preserva_header_original_da_secao_3(self, _):
        novo_plano, _ = _inserir_links_youtube(PLANO_COM_SEC3, "MATEMÁTICA", 1)
        self.assertIn("TÓPICOS DE VÍDEO-AULAS PARA PESQUISA", novo_plano)

    @patch("app.agent.agent.buscar_videos", return_value=VIDEOS_FAKE)
    def test_preserva_secao_4(self, _):
        novo_plano, _ = _inserir_links_youtube(PLANO_COM_SEC3, "MATEMÁTICA", 1)
        self.assertIn("MAPA DE PRÉ-REQUISITOS", novo_plano)
        self.assertIn("Conceito de variável e equação.", novo_plano)

    @patch("app.agent.agent.buscar_videos", return_value=VIDEOS_FAKE)
    def test_preserva_secoes_1_e_2(self, _):
        novo_plano, _ = _inserir_links_youtube(PLANO_COM_SEC3, "MATEMÁTICA", 1)
        self.assertIn("OBJETIVOS DE APRENDIZAGEM", novo_plano)
        self.assertIn("CONTEÚDOS QUE O ALUNO DEVE ESTUDAR", novo_plano)

    @patch("app.agent.agent.buscar_videos", return_value=[])
    def test_retorna_videos_vazio_quando_api_falha(self, _):
        _, videos = _inserir_links_youtube(PLANO_COM_SEC3, "MATEMÁTICA", 1)
        self.assertEqual(videos, [])

    @patch("app.agent.agent.buscar_videos", return_value=VIDEOS_FAKE * 5)
    def test_limita_a_4_videos(self, _):
        _, videos = _inserir_links_youtube(PLANO_COM_SEC3, "MATEMÁTICA", 1)
        self.assertLessEqual(len(videos), 4)

    @patch("app.agent.agent.buscar_videos", return_value=VIDEOS_FAKE)
    def test_conteudo_antigo_da_secao_3_nao_permanece(self, _):
        """O texto original sugerido pelo LLM deve ser removido."""
        novo_plano, _ = _inserir_links_youtube(PLANO_COM_SEC3, "MATEMÁTICA", 1)
        # O tópico original "equações lineares básicas" deve ser substituído
        self.assertNotIn("equações lineares básicas", novo_plano)

    @patch("app.agent.agent.buscar_videos", return_value=VIDEOS_FAKE)
    def test_cada_video_tem_titulo_canal_e_link(self, _):
        novo_plano, _ = _inserir_links_youtube(PLANO_COM_SEC3, "MATEMÁTICA", 1)
        self.assertIn("Canal:", novo_plano)
        self.assertIn("Link:", novo_plano)

    @patch("app.agent.agent.buscar_videos")
    def test_fallback_query_quando_secao_sem_topicos(self, mock_yt):
        """Quando seção 3 existe mas não tem tópicos legíveis, usa query de fallback."""
        mock_yt.return_value = VIDEOS_FAKE
        plano_sem_topicos = (
            "1. OBJETIVOS\nTexto.\n\n"
            "3. TÓPICOS DE VÍDEO-AULAS PARA PESQUISA\n\n"
            "4. MAPA DE PRÉ-REQUISITOS\nTexto."
        )
        novo_plano, videos = _inserir_links_youtube(plano_sem_topicos, "MATEMÁTICA", 2)
        mock_yt.assert_called()
        args = mock_yt.call_args[0][0]
        self.assertIn("MATEMÁTICA", args)


if __name__ == "__main__":
    unittest.main()
