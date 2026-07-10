"""
Testes para app/generate_pdf/generate_pdf.py
"""
import os
import unittest
from pathlib import Path

from app.generate_pdf.generate_pdf import normalizar_texto_pdf, gerar_pdf

PASTA_PDFS = Path("static/pdfs")


class TestNormalizarTextoPdf(unittest.TestCase):

    def test_troca_travessao(self):
        resultado = normalizar_texto_pdf("texto – com – travessão")
        self.assertNotIn("–", resultado)
        self.assertIn("-", resultado)

    def test_troca_aspas_tipograficas(self):
        resultado = normalizar_texto_pdf('“citação”')
        self.assertNotIn("“", resultado)
        self.assertNotIn("”", resultado)
        self.assertIn('"', resultado)

    def test_troca_reticencias(self):
        resultado = normalizar_texto_pdf("e assim… continua")
        self.assertNotIn("…", resultado)
        self.assertIn("...", resultado)

    def test_troca_bullet(self):
        resultado = normalizar_texto_pdf("• item um")
        self.assertNotIn("•", resultado)

    def test_texto_simples_sem_alteracao(self):
        texto = "Texto simples sem caracteres especiais"
        resultado = normalizar_texto_pdf(texto)
        self.assertEqual(resultado, texto)

    def test_retorna_string(self):
        resultado = normalizar_texto_pdf("qualquer coisa")
        self.assertIsInstance(resultado, str)

    def test_seta_direita(self):
        resultado = normalizar_texto_pdf("A → B")
        self.assertNotIn("→", resultado)
        self.assertIn("->", resultado)


class TestGerarPdf(unittest.TestCase):

    PDFS_CRIADOS = []

    def tearDown(self):
        for nome in self.PDFS_CRIADOS:
            caminho = PASTA_PDFS / nome
            if caminho.exists():
                caminho.unlink()
        self.PDFS_CRIADOS.clear()

    def test_retorna_nome_arquivo(self):
        nome = gerar_pdf("Conteúdo de teste.")
        self.PDFS_CRIADOS.append(nome)
        self.assertIsInstance(nome, str)
        self.assertTrue(nome.endswith(".pdf"))

    def test_arquivo_criado_em_disco(self):
        nome = gerar_pdf("Plano simples de teste.")
        self.PDFS_CRIADOS.append(nome)
        caminho = PASTA_PDFS / nome
        self.assertTrue(caminho.exists())

    def test_arquivo_nao_vazio(self):
        nome = gerar_pdf("Plano simples de teste.")
        self.PDFS_CRIADOS.append(nome)
        caminho = PASTA_PDFS / nome
        self.assertGreater(caminho.stat().st_size, 0)

    def test_nomes_unicos_por_chamada(self):
        nome1 = gerar_pdf("Texto 1")
        nome2 = gerar_pdf("Texto 2")
        self.PDFS_CRIADOS.extend([nome1, nome2])
        self.assertNotEqual(nome1, nome2)

    def test_texto_com_bold_markdown(self):
        nome = gerar_pdf("**Título em negrito**\nPalavra comum.")
        self.PDFS_CRIADOS.append(nome)
        caminho = PASTA_PDFS / nome
        self.assertTrue(caminho.exists())

    def test_texto_multilinhas(self):
        texto = "\n".join([f"Linha {i}" for i in range(20)])
        nome = gerar_pdf(texto)
        self.PDFS_CRIADOS.append(nome)
        caminho = PASTA_PDFS / nome
        self.assertTrue(caminho.exists())

    def test_texto_vazio_nao_quebra(self):
        try:
            nome = gerar_pdf("")
            self.PDFS_CRIADOS.append(nome)
        except Exception as e:
            self.fail(f"gerar_pdf('') lançou exceção: {e}")


if __name__ == "__main__":
    unittest.main()
