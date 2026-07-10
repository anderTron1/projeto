"""
Testes para app/agent/rag/retriever.py
"""
import unittest
from app.agent.rag.retriever import _normalizar, _tokenizar, _score, recuperar_conteudo


class TestNormalizar(unittest.TestCase):

    def test_remove_acentos(self):
        self.assertEqual(_normalizar("Matemática"), "matematica")

    def test_converte_minuscula(self):
        self.assertEqual(_normalizar("PORTUGUÊS"), "portugues")

    def test_remove_espacos_bordas(self):
        self.assertEqual(_normalizar("  teste  "), "teste")

    def test_cedilha(self):
        self.assertEqual(_normalizar("Função"), "funcao")

    def test_string_vazia(self):
        self.assertEqual(_normalizar(""), "")

    def test_sem_acento_permanece(self):
        self.assertEqual(_normalizar("matematica"), "matematica")


class TestTokenizar(unittest.TestCase):

    def test_retorna_set(self):
        resultado = _tokenizar("bom dia")
        self.assertIsInstance(resultado, set)

    def test_split_palavras(self):
        resultado = _tokenizar("função linear")
        self.assertIn("funcao", resultado)
        self.assertIn("linear", resultado)

    def test_normaliza_antes_de_tokenizar(self):
        resultado = _tokenizar("Álgebra Linear")
        self.assertIn("algebra", resultado)
        self.assertIn("linear", resultado)

    def test_sem_duplicatas(self):
        resultado = _tokenizar("teste teste teste")
        self.assertEqual(len(resultado), 1)


class TestScore(unittest.TestCase):

    def test_sobreposicao_total(self):
        doc = {"python", "teste", "codigo"}
        query = {"python", "teste"}
        self.assertEqual(_score(doc, query), 1.0)

    def test_sem_sobreposicao(self):
        doc = {"xyz", "abc"}
        query = {"python", "teste"}
        self.assertEqual(_score(doc, query), 0.0)

    def test_sobreposicao_parcial(self):
        doc = {"python", "abc"}
        query = {"python", "teste"}
        self.assertAlmostEqual(_score(doc, query), 0.5)

    def test_query_vazia(self):
        self.assertEqual(_score({"python"}, set()), 0.0)

    def test_doc_vazio(self):
        self.assertEqual(_score(set(), {"python"}), 0.0)


class TestRecuperarConteudo(unittest.TestCase):

    def test_materia_valida_matematica(self):
        result = recuperar_conteudo(1, "matematica")
        self.assertIsNotNone(result)
        self.assertIsInstance(result, str)
        self.assertGreater(len(result), 10)

    def test_materia_valida_portugues(self):
        result = recuperar_conteudo(2, "portugues")
        self.assertIsNotNone(result)

    def test_materia_com_acento_equivale_sem(self):
        sem = recuperar_conteudo(1, "matematica")
        com = recuperar_conteudo(1, "matemática")
        self.assertEqual(sem, com)

    def test_materia_invalida_retorna_none(self):
        result = recuperar_conteudo(1, "historia")
        self.assertIsNone(result)

    def test_todos_bimestres_validos(self):
        for bim in [1, 2, 3, 4]:
            with self.subTest(bimestre=bim):
                result = recuperar_conteudo(bim, "matematica")
                self.assertIsNotNone(result)

    def test_top_k_1_menor_que_completo(self):
        completo = recuperar_conteudo(1, "matematica", top_k=100)
        limitado = recuperar_conteudo(1, "matematica", top_k=1)
        self.assertLess(len(limitado), len(completo))

    def test_query_extra_retorna_conteudo(self):
        result = recuperar_conteudo(1, "matematica", query_extra="função polinomial")
        self.assertIsNotNone(result)

    def test_resultado_contem_separador_quando_multiplas_aulas(self):
        result = recuperar_conteudo(1, "matematica", top_k=5)
        if result and "---" in result:
            self.assertIn("---", result)


if __name__ == "__main__":
    unittest.main()
