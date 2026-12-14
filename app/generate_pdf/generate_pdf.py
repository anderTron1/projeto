
import os
import re
import uuid
import tempfile
import shutil

import matplotlib
matplotlib.use("Agg")

# API orientada a objetos do Matplotlib (sem pyplot): o pyplot guarda estado
# global e não é seguro quando dois PDFs são gerados ao mesmo tempo em threads
# diferentes (ex.: duas mensagens do WhatsApp processadas em paralelo).
from matplotlib.figure import Figure
from pathlib import Path

from PIL import Image
from datetime import datetime
from fpdf import FPDF


# ============================================================
# CONFIGURAÇÕES
# ============================================================

# Caminhos absolutos: funcionam independentemente da pasta de onde o servidor
# foi iniciado (o Flask serve /static a partir da raiz do projeto).
RAIZ_PROJETO = Path(__file__).resolve().parents[2]
PASTA_PDFS = str(RAIZ_PROJETO / "static" / "pdfs")
PASTA_FORMULAS = str(RAIZ_PROJETO / "static" / "formulas")

DPI = 220
FONTE_FORMULA = 18
FONTE_TEXTO = 12

MARGEM_ESQUERDA = 15
MARGEM_DIREITA = 15
MARGEM_SUPERIOR = 10
MARGEM_INFERIOR = 15


# ============================================================
# NORMALIZAÇÃO DE TEXTO
# ============================================================

def normalizar_texto_pdf(texto):

    substituicoes = {
        "–": "-",
        "—": "-",
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
        "•": "-",
        "…": "...",
        "→": "->",
        "←": "<-",
        "×": "x",
        "÷": "/",
    }

    texto = str(texto or "")

    for original, substituto in substituicoes.items():
        texto = texto.replace(original, substituto)

    return texto.encode(
        "latin-1",
        "replace"
    ).decode("latin-1")


# ============================================================
# NORMALIZAÇÃO LATEX
# ============================================================

def normalizar_latex(latex):

    substituicoes = {
        r"\iff": r"\Leftrightarrow",
        r"\implies": r"\Rightarrow",
        r"\impliedby": r"\Leftarrow",
        r"\dfrac": r"\frac",
        r"\tfrac": r"\frac",
        r"\cdot": r"\cdot",
        r"\lvert": r"\vert",
        r"\rvert": r"\vert",
    }

    for original, substituto in substituicoes.items():
        latex = latex.replace(original, substituto)

    return latex.strip()


# ============================================================
# RENDERIZAÇÃO LATEX PARA PNG
# ============================================================

def renderizar_formula(latex):

    os.makedirs(PASTA_FORMULAS, exist_ok=True)

    latex = normalizar_latex(latex)

    nome = f"formula_{uuid.uuid4().hex}.png"

    caminho = os.path.join(
        PASTA_FORMULAS,
        nome
    )

    fig = Figure(figsize=(8, 1))

    fig.text(
        0.5,
        0.5,
        f"${latex}$",
        fontsize=FONTE_FORMULA,
        ha="center",
        va="center"
    )

    fig.savefig(
        caminho,
        format="png",
        bbox_inches="tight",
        transparent=True,
        dpi=DPI,
        pad_inches=0.12
    )

    with Image.open(caminho) as imagem:

        largura_px, altura_px = imagem.size

    largura_mm = largura_px / DPI * 25.4
    altura_mm = altura_px / DPI * 25.4

    return caminho, largura_mm, altura_mm


# ============================================================
# CLASSE PDF
# ============================================================

class PDFPlano(FPDF):

    def __init__(self, aluno=None):

        super().__init__()

        self.aluno = normalizar_texto_pdf(aluno or "")

        self.set_margins(
            MARGEM_ESQUERDA,
            MARGEM_SUPERIOR,
            MARGEM_DIREITA
        )

        self.set_auto_page_break(
            auto=True,
            margin=MARGEM_INFERIOR
        )

    def header(self):

        self.set_font("Arial", "B", 14)

        self.cell(
            0,
            9,
            "Plano de Aula",
            align="C",
            new_x="LMARGIN",
            new_y="NEXT"
        )

        self.set_font("Arial", "", 10)

        data = datetime.now().strftime("%d/%m/%Y")

        if self.aluno:

            data = f"Aluno(a): {self.aluno} | {data}"

        self.cell(
            0,
            7,
            data,
            align="C",
            new_x="LMARGIN",
            new_y="NEXT"
        )

        self.ln(3)

        self.line(
            self.l_margin,
            self.get_y(),
            self.w - self.r_margin,
            self.get_y()
        )

        self.ln(7)

    def footer(self):

        self.set_y(-12)

        self.set_font("Arial", "I", 8)

        self.cell(
            0,
            8,
            f"Pagina {self.page_no()}",
            align="C"
        )


# ============================================================
# INSERÇÃO SEGURA DE FÓRMULAS
# ============================================================

def inserir_formula(pdf, latex, arquivos_temporarios):

    caminho = None

    try:

        caminho, largura, altura = renderizar_formula(latex)

        arquivos_temporarios.append(caminho)

        largura_maxima = (
            pdf.w - pdf.l_margin - pdf.r_margin
        )

        # Redimensiona fórmulas largas
        if largura > largura_maxima:

            fator = largura_maxima / largura

            largura *= fator
            altura *= fator

        # Espaço antes da fórmula
        pdf.ln(4)

        # Verifica espaço disponível
        if pdf.get_y() + altura + 10 > pdf.page_break_trigger:

            pdf.add_page()

        # Centraliza a fórmula
        x = (pdf.w - largura) / 2

        y = pdf.get_y()

        # Insere imagem
        pdf.image(
            caminho,
            x=x,
            y=y,
            w=largura,
            h=altura
        )

        # Atualiza posição do cursor.
        # Fundamental para evitar sobreposição.
        pdf.set_xy(
            pdf.l_margin,
            y + altura + 6
        )

    except Exception as erro:

        print(f"Erro ao renderizar formula: {latex}")
        print(f"Detalhes: {erro}")

        pdf.set_font("Arial", "", 10)

        pdf.multi_cell(
            0,
            7,
            normalizar_texto_pdf(
                f"[Formula nao renderizada: {latex}]"
            )
        )

        pdf.set_font("Arial", "", FONTE_TEXTO)

    finally:

        if caminho and os.path.exists(caminho):

            try:
                os.remove(caminho)
            except OSError:
                pass

            if caminho in arquivos_temporarios:
                arquivos_temporarios.remove(caminho)


# ============================================================
# TEXTO COM NEGRITO E ITÁLICO
# ============================================================

def processar_formatacao(pdf, texto):

    padrao = re.compile(
        r"(\*\*.*?\*\*|\*[^*]+?\*)"
    )

    partes = padrao.split(texto)

    for parte in partes:

        if not parte:
            continue

        if parte.startswith("**") and parte.endswith("**"):

            pdf.set_font("Arial", "B", FONTE_TEXTO)

            pdf.write(
                7,
                normalizar_texto_pdf(parte[2:-2])
            )

        elif parte.startswith("*") and parte.endswith("*"):

            pdf.set_font("Arial", "I", FONTE_TEXTO)

            pdf.write(
                7,
                normalizar_texto_pdf(parte[1:-1])
            )

        else:

            pdf.set_font("Arial", "", FONTE_TEXTO)

            pdf.write(
                7,
                normalizar_texto_pdf(parte)
            )

    pdf.set_font("Arial", "", FONTE_TEXTO)


# ============================================================
# PROCESSAMENTO DE TEXTO NORMAL
# ============================================================

def processar_texto(pdf, texto):

    linhas = texto.split("\n")

    for linha in linhas:

        linha = linha.strip()

        if not linha:

            pdf.ln(5)
            continue

        # Detecta títulos em letras maiúsculas
        if len(linha) < 80 and linha.isupper():

            pdf.set_font("Arial", "B", 13)

            pdf.multi_cell(
                0,
                8,
                normalizar_texto_pdf(linha)
            )

            pdf.set_font("Arial", "", FONTE_TEXTO)

            pdf.ln(2)

            continue

        # Processa negrito e itálico
        processar_formatacao(pdf, linha)

        pdf.ln(7)


# ============================================================
# PARSER DE FÓRMULAS E TEXTO
# ============================================================

def processar_conteudo(pdf, texto, arquivos_temporarios):

    # Reconhece fórmulas inline e em bloco
    padrao = re.compile(
        r"\\\((.*?)\\\)"       # \( fórmula \)
        r"|\\\[(.*?)\\\]"      # \[ fórmula \]
        r"|\$\$(.*?)\$\$",     # $$ fórmula $$
        re.DOTALL
    )

    posicao = 0

    for resultado in padrao.finditer(texto):

        # Texto anterior à fórmula
        texto_anterior = texto[posicao:resultado.start()]

        if texto_anterior:

            processar_texto(
                pdf,
                texto_anterior
            )

        # Identifica qual grupo contém a fórmula
        latex = next(
            grupo
            for grupo in resultado.groups()
            if grupo is not None
        )

        # Todas as fórmulas ocupam uma linha própria.
        # Isso evita sobreposição entre texto e imagem.
        inserir_formula(
            pdf,
            latex,
            arquivos_temporarios
        )

        posicao = resultado.end()

    # Processa o restante do conteúdo
    restante = texto[posicao:]

    if restante:

        processar_texto(
            pdf,
            restante
        )


# ============================================================
# VÍDEO-AULAS
# ============================================================

def adicionar_videos(pdf, videos):

    if not videos:
        return

    pdf.ln(5)

    pdf.line(
        pdf.l_margin,
        pdf.get_y(),
        pdf.w - pdf.r_margin,
        pdf.get_y()
    )

    pdf.ln(6)

    pdf.set_font("Arial", "B", 13)

    pdf.cell(
        0,
        8,
        "VIDEO-AULAS SUGERIDAS",
        new_x="LMARGIN",
        new_y="NEXT"
    )

    for i, video in enumerate(videos, 1):

        titulo = normalizar_texto_pdf(
            video.get("titulo", "")
        )

        canal = normalizar_texto_pdf(
            video.get("canal", "")
        )

        url = str(video.get("url", "")).strip()

        pdf.set_font("Arial", "B", 11)

        pdf.multi_cell(
            0,
            7,
            f"{i}. {titulo}"
        )

        pdf.set_font("Arial", "", 10)

        pdf.multi_cell(
            0,
            6,
            f"Canal: {canal}"
        )

        if url:

            pdf.set_font("Arial", "U", 9)

            pdf.set_text_color(0, 0, 180)

            # Link clicável no PDF
            pdf.multi_cell(
                0,
                6,
                normalizar_texto_pdf(url),
                link=url
            )

            pdf.set_text_color(0, 0, 0)

        pdf.ln(3)


# ============================================================
# FUNÇÃO PRINCIPAL
# ============================================================

def gerar_pdf(texto, videos=None, aluno=None):

    os.makedirs(PASTA_PDFS, exist_ok=True)
    os.makedirs(PASTA_FORMULAS, exist_ok=True)

    nome = f"plano_aula_{uuid.uuid4().hex}.pdf"

    caminho_pdf = os.path.join(
        PASTA_PDFS,
        nome
    )

    arquivos_temporarios = []

    pdf = PDFPlano(aluno=aluno)

    try:

        pdf.add_page()

        pdf.set_font(
            "Arial",
            "",
            FONTE_TEXTO
        )

        # Processa o conteúdo completo preservando
        # a ordem original entre texto e fórmulas.
        processar_conteudo(
            pdf,
            texto,
            arquivos_temporarios
        )

        # Adiciona vídeos
        adicionar_videos(
            pdf,
            videos
        )

        # Gera o arquivo
        pdf.output(caminho_pdf)

        return nome

    finally:

        # Remove somente arquivos temporários
        # criados por esta execução.
        for arquivo in arquivos_temporarios:

            if os.path.exists(arquivo):

                try:
                    os.remove(arquivo)
                except OSError:
                    pass
