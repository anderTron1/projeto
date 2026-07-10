"""
Testes para funções utilitárias de app/agent/agent.py
(normalização, sessões, menus, busca, notas).
"""
import unittest
import pandas as pd
from unittest.mock import MagicMock

import app.agent.agent as agent_mod
from app.agent.agent import (
    _norm, _session, _reset, _disciplinas, _turmas, _menu,
    _buscar_aluno, _bims_abaixo, _bims_com_nota,
    _listar_com_dificuldade, _fmt_aluno_dificuldade,
    NOTA_DIFICULDADE, SESSIONS,
)


# ── Helpers de teste ───────────────────────────────────────────────────────────
def _make_row(**kwargs) -> pd.Series:
    defaults = {
        "aluno": "Teste Aluno",
        "disciplina": "MATEMÁTICA",
        "turma": "1A",
        "ano_letivo": 2024,
        "nota_1bim": None,
        "nota_2bim": None,
        "nota_3bim": None,
        "nota_4bim": None,
        "status": "Aprovado",
    }
    defaults.update(kwargs)
    return pd.Series(defaults)


# ── Normalização ───────────────────────────────────────────────────────────────
class TestNorm(unittest.TestCase):

    def test_remove_acento(self):
        self.assertEqual(_norm("Ação"), "acao")

    def test_minusculo(self):
        self.assertEqual(_norm("TURMA"), "turma")

    def test_strip(self):
        self.assertEqual(_norm("  olá  "), "ola")

    def test_cedilha(self):
        self.assertEqual(_norm("Educação"), "educacao")


# ── Gerenciamento de sessão ────────────────────────────────────────────────────
class TestSession(unittest.TestCase):

    def setUp(self):
        SESSIONS.clear()

    def tearDown(self):
        SESSIONS.clear()

    def test_cria_nova_sessao(self):
        s = _session("tel1")
        self.assertIn("tel1", SESSIONS)
        self.assertIsNone(s["etapa"])

    def test_reutiliza_sessao_existente(self):
        s1 = _session("tel1")
        s1["etapa"] = "inicial"
        s2 = _session("tel1")
        self.assertEqual(s2["etapa"], "inicial")

    def test_sessoes_isoladas(self):
        s1 = _session("tel1")
        s2 = _session("tel2")
        s1["etapa"] = "apos_plano"
        self.assertIsNone(s2["etapa"])

    def test_reset_limpa_sessao(self):
        _session("tel1")["etapa"] = "inicial"
        _reset("tel1")
        self.assertNotIn("tel1", SESSIONS)

    def test_reset_manter_llm(self):
        mock_llm = MagicMock()
        s = _session("tel1")
        s["llm"] = mock_llm
        s["etapa"] = "apos_plano"
        _reset("tel1", manter_llm=True)
        # Sessão nova foi criada com o mesmo LLM
        s2 = _session("tel1")
        self.assertEqual(s2["llm"], mock_llm)
        self.assertIsNone(s2["etapa"])

    def test_reset_telefone_inexistente_nao_quebra(self):
        _reset("telefone_que_nao_existe")  # não deve lançar exceção


# ── Menu ───────────────────────────────────────────────────────────────────────
class TestMenu(unittest.TestCase):

    def test_contem_titulo(self):
        resultado = _menu("Título", ["A", "B"])
        self.assertIn("Título", resultado)

    def test_contem_itens_numerados(self):
        resultado = _menu("Título", ["Matemática", "Português"])
        self.assertIn("1 - Matemática", resultado)
        self.assertIn("2 - Português", resultado)

    def test_lista_vazia(self):
        resultado = _menu("Sem itens", [])
        self.assertIn("Sem itens", resultado)

    def test_formato_bold_whatsapp(self):
        resultado = _menu("Disciplinas", ["A"])
        self.assertIn("*Disciplinas*", resultado)


# ── Disciplinas e Turmas ───────────────────────────────────────────────────────
class TestDisciplinasETurmas(unittest.TestCase):

    def test_disciplinas_retorna_lista(self):
        resultado = _disciplinas()
        self.assertIsInstance(resultado, list)
        self.assertGreater(len(resultado), 0)

    def test_disciplinas_ordenadas(self):
        resultado = _disciplinas()
        self.assertEqual(resultado, sorted(resultado))

    def test_disciplinas_sem_duplicatas(self):
        resultado = _disciplinas()
        self.assertEqual(len(resultado), len(set(resultado)))

    def test_turmas_retorna_lista(self):
        resultado = _turmas()
        self.assertIsInstance(resultado, list)
        self.assertGreater(len(resultado), 0)

    def test_turmas_ordenadas(self):
        resultado = _turmas()
        self.assertEqual(resultado, sorted(resultado))


# ── Busca de aluno ─────────────────────────────────────────────────────────────
class TestBuscarAluno(unittest.TestCase):

    def _primeira_disciplina_e_turma(self):
        disc = _disciplinas()[0]
        turma = _turmas()[0]
        return disc, turma

    def test_busca_nome_parcial(self):
        disc, turma = self._primeira_disciplina_e_turma()
        df = agent_mod._df_notas
        amostra = df[(df["disciplina"] == disc) & (df["turma"] == turma)]
        if amostra.empty:
            self.skipTest("Sem alunos para essa combinação")
        primeiro = amostra.iloc[0]["aluno"]
        palavra = primeiro.split()[0]
        resultado = _buscar_aluno(palavra, disc, turma)
        self.assertFalse(resultado.empty)
        self.assertTrue(resultado["aluno"].str.contains(palavra, case=False).any())

    def test_busca_nome_inexistente(self):
        disc, turma = self._primeira_disciplina_e_turma()
        resultado = _buscar_aluno("XYZNONEXISTENT999", disc, turma)
        self.assertTrue(resultado.empty)

    def test_busca_turma_errada(self):
        disc = _disciplinas()[0]
        resultado = _buscar_aluno("Silva", disc, "TURMA_INEXISTENTE")
        self.assertTrue(resultado.empty)


# ── Notas e bimestres ──────────────────────────────────────────────────────────
class TestBimestres(unittest.TestCase):

    def test_bims_abaixo_nota_baixa(self):
        row = _make_row(nota_1bim=3.5, nota_2bim=7.0)
        resultado = _bims_abaixo(row)
        bims = [b for b, _ in resultado]
        self.assertIn(1, bims)
        self.assertNotIn(2, bims)

    def test_bims_abaixo_todas_acima(self):
        row = _make_row(nota_1bim=7.0, nota_2bim=8.0, nota_3bim=9.0, nota_4bim=6.0)
        resultado = _bims_abaixo(row)
        self.assertEqual(resultado, [])

    def test_bims_abaixo_nota_nula_ignorada(self):
        row = _make_row(nota_1bim=None, nota_2bim=5.0)
        resultado = _bims_abaixo(row)
        bims = [b for b, _ in resultado]
        self.assertNotIn(1, bims)
        self.assertIn(2, bims)

    def test_bims_abaixo_exatamente_no_limite(self):
        row = _make_row(nota_1bim=NOTA_DIFICULDADE)
        resultado = _bims_abaixo(row)
        self.assertEqual(resultado, [])

    def test_bims_abaixo_retorna_nota_correta(self):
        row = _make_row(nota_3bim=4.2)
        resultado = _bims_abaixo(row)
        self.assertEqual(len(resultado), 1)
        bim, nota = resultado[0]
        self.assertEqual(bim, 3)
        self.assertAlmostEqual(nota, 4.2)

    def test_bims_com_nota_ignora_nulos(self):
        row = _make_row(nota_1bim=7.0, nota_2bim=None, nota_3bim=5.5, nota_4bim=None)
        resultado = _bims_com_nota(row)
        bims = [b for b, _ in resultado]
        self.assertIn(1, bims)
        self.assertIn(3, bims)
        self.assertNotIn(2, bims)
        self.assertNotIn(4, bims)

    def test_bims_com_nota_todos_nulos(self):
        row = _make_row()
        resultado = _bims_com_nota(row)
        self.assertEqual(resultado, [])

    def test_bims_com_nota_ordem_crescente(self):
        row = _make_row(nota_1bim=7.0, nota_2bim=6.5, nota_3bim=5.0, nota_4bim=8.0)
        resultado = _bims_com_nota(row)
        bims = [b for b, _ in resultado]
        self.assertEqual(bims, [1, 2, 3, 4])


# ── Listar com dificuldade ─────────────────────────────────────────────────────
class TestListarComDificuldade(unittest.TestCase):

    def test_retorna_lista(self):
        disc = _disciplinas()[0]
        turma = _turmas()[0]
        resultado = _listar_com_dificuldade(disc, turma)
        self.assertIsInstance(resultado, list)

    def test_todos_tem_nota_abaixo(self):
        disc = _disciplinas()[0]
        turma = _turmas()[0]
        resultado = _listar_com_dificuldade(disc, turma)
        for entrada in resultado:
            self.assertTrue(len(entrada["bims"]) > 0)
            for _, nota in entrada["bims"]:
                self.assertLess(nota, NOTA_DIFICULDADE)

    def test_ordenado_por_nome(self):
        disc = _disciplinas()[0]
        turma = _turmas()[0]
        resultado = _listar_com_dificuldade(disc, turma)
        nomes = [e["aluno"] for e in resultado]
        self.assertEqual(nomes, sorted(nomes))

    def test_turma_invalida_retorna_vazio(self):
        disc = _disciplinas()[0]
        resultado = _listar_com_dificuldade(disc, "TURMA_XXX")
        self.assertEqual(resultado, [])


# ── Formatação de aluno com dificuldade ───────────────────────────────────────
class TestFmtAlunoDificuldade(unittest.TestCase):

    def test_contem_nome(self):
        entrada = {"aluno": "João Silva", "bims": [(2, 4.5)]}
        resultado = _fmt_aluno_dificuldade(entrada)
        self.assertIn("João Silva", resultado)

    def test_contem_bimestre_e_nota(self):
        entrada = {"aluno": "Maria", "bims": [(1, 3.8), (3, 5.2)]}
        resultado = _fmt_aluno_dificuldade(entrada)
        self.assertIn("1º Bim", resultado)
        self.assertIn("3º Bim", resultado)
        self.assertIn("3.8", resultado)
        self.assertIn("5.2", resultado)

    def test_formato_com_multiplos_bimestres(self):
        entrada = {"aluno": "X", "bims": [(1, 2.0), (2, 3.5), (4, 4.9)]}
        resultado = _fmt_aluno_dificuldade(entrada)
        self.assertIn("|", resultado)


if __name__ == "__main__":
    unittest.main()
