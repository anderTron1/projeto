"""
Testes para app/agent/plano_base.py
"""
import unittest
from unittest.mock import patch

from app.agent.plano_base import obter_plano_base


class TestObterPlanoBase(unittest.TestCase):

    def test_materia_valida_retorna_string(self):
        resultado = obter_plano_base(1, "matematica")
        self.assertIsNotNone(resultado)
        self.assertIsInstance(resultado, str)
        self.assertGreater(len(resultado), 0)

    def test_materia_invalida_retorna_none(self):
        resultado = obter_plano_base(1, "historia")
        self.assertIsNone(resultado)

    def test_bimestre_2_portugues(self):
        resultado = obter_plano_base(2, "portugues")
        self.assertIsNotNone(resultado)

    def test_materia_com_acento(self):
        sem = obter_plano_base(1, "matematica")
        com = obter_plano_base(1, "matemática")
        self.assertEqual(sem, com)

    def test_todos_bimestres_matematica(self):
        for bim in [1, 2, 3, 4]:
            with self.subTest(bimestre=bim):
                resultado = obter_plano_base(bim, "matematica")
                self.assertIsNotNone(resultado, f"Sem conteúdo para bimestre {bim}")

    def test_query_extra_nao_altera_resultado_none(self):
        sem_query = obter_plano_base(1, "historia")
        com_query = obter_plano_base(1, "historia", query_extra="extra")
        self.assertIsNone(sem_query)
        self.assertIsNone(com_query)

    def test_query_extra_retorna_conteudo(self):
        resultado = obter_plano_base(1, "matematica", query_extra="função linear")
        self.assertIsNotNone(resultado)

    def test_delega_para_retriever(self):
        with patch("app.agent.plano_base.recuperar_conteudo") as mock_rec:
            mock_rec.return_value = "CONTEÚDO MOCKADO"
            resultado = obter_plano_base(3, "portugues", query_extra="pronome")
            mock_rec.assert_called_once_with(3, "portugues", "pronome")
            self.assertEqual(resultado, "CONTEÚDO MOCKADO")


if __name__ == "__main__":
    unittest.main()
