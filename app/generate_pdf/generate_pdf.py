from fpdf import FPDF
from datetime import datetime
import re
import os
import uuid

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
        "←": "<-"
    }
    for k, v in substituicoes.items():
        texto = texto.replace(k, v)

    return texto.encode("latin-1", "ignore").decode("latin-1")

class PDFPlano(FPDF):
    def header(self):
        self.set_font("Arial", "B", 14)
        self.cell(0, 10, "Plano de Aula", ln=True, align="C")
        self.set_font("Arial", "", 10)
        self.cell(0, 8, datetime.now().strftime("%d/%m/%Y"), ln=True, align="C")
        self.ln(5)
        self.line(10, 28, 200, 28)
        self.ln(10)

    def footer(self):
        self.set_y(-15)
        self.set_font("Arial", "I", 8)
        self.cell(0, 10, f"Página {self.page_no()}", align="C")

def gerar_pdf(texto, videos=None):
    texto = normalizar_texto_pdf(texto)

    pasta = "static/pdfs"
    os.makedirs(pasta, exist_ok=True)

    nome = f"plano_aula_{uuid.uuid4().hex}.pdf"
    caminho = os.path.join(pasta, nome)

    pdf = PDFPlano()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_font("Arial", size=12)

    for linha in texto.split("\n"):
        linha = linha.strip()
        if not linha:
            pdf.ln(5)
            continue

        if len(linha) < 40 and linha.isupper():
            pdf.set_font("Arial", "B", 13)
            pdf.cell(0, 8, linha, ln=True)
            pdf.set_font("Arial", "", 12)
            continue

        partes = re.split(r"(\*\*.*?\*\*|\*.*?\*)", linha)
        for parte in partes:
            if parte.startswith("**") and parte.endswith("**"):
                pdf.set_font("Arial", "B", 12)
                pdf.write(8, parte[2:-2])
                pdf.set_font("Arial", "", 12)
            elif parte.startswith("*") and parte.endswith("*"):
                pdf.set_font("Arial", "I", 12)
                pdf.write(8, parte[1:-1])
                pdf.set_font("Arial", "", 12)
            else:
                pdf.write(8, parte)
        pdf.ln(8)

    if videos:
        pdf.ln(6)
        pdf.line(10, pdf.get_y(), 200, pdf.get_y())
        pdf.ln(6)
        pdf.set_font("Arial", "B", 13)
        pdf.cell(0, 8, "VIDEO-AULAS SUGERIDAS", ln=True)
        pdf.ln(2)
        for i, v in enumerate(videos, 1):
            titulo = normalizar_texto_pdf(v.get("titulo", ""))
            canal = normalizar_texto_pdf(v.get("canal", ""))
            url = v.get("url", "")
            pdf.set_font("Arial", "B", 11)
            pdf.multi_cell(0, 7, f"{i}. {titulo}")
            pdf.set_font("Arial", "", 10)
            pdf.cell(0, 6, f"   Canal: {canal}", ln=True)
            pdf.set_font("Arial", "I", 10)
            pdf.cell(0, 6, f"   {url}", ln=True)
            pdf.set_font("Arial", "", 12)
            pdf.ln(3)

    pdf.output(caminho)
    return nome
