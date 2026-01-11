import pandas as pd
import os
import re
import unidecode
import spacy
from dotenv import load_dotenv

from app.agent.plano_base import obter_plano_base
from app.generate_pdf.generate_pdf import gerar_pdf
from app.agent.llm.factory import get_llm_agent

# =========================================================
# SETUP
# =========================================================
load_dotenv()

llm = get_llm_agent()
nlp = spacy.load("pt_core_news_sm")

NOTAS_CSV = os.getenv("NOTAS_ALUNOS")
df = pd.read_csv(NOTAS_CSV)

# =========================================================
# MEMÓRIA DE CONVERSA
# =========================================================
ULTIMA_CONSULTA = {
    "aluno": None,
    "disciplina": None,
    "bimestre": None,
    "nota": None
}

ULTIMAS_OPCOES = []

# =========================================================
# CONSTANTES
# =========================================================
STOPWORDS_NOMES = {
    "aluna", "aluno", "professor", "professora",
    "sr", "sra", "senhor", "senhora"
}

# =========================================================
# UTILITÁRIOS
# =========================================================
def normalizar(texto):
    return unidecode.unidecode(str(texto)).strip().lower()


def limpar_nome_extraido(nome):
    partes = nome.split()
    partes_limpas = [
        p for p in partes
        if normalizar(p) not in STOPWORDS_NOMES
    ]
    return " ".join(partes_limpas)


def extrair_nome_spacy(texto):
    doc = nlp(texto)
    for ent in doc.ents:
        if ent.label_ == "PER":
            nome = limpar_nome_extraido(ent.text)
            if nome:
                return nome
    return None


def extrair_disciplina(texto):
    match = re.search(
        r"(?:mat[eé]ria|de|em)\s+([\wáéíóúç\s]+?)(?:no|na|em|$)",
        texto,
        re.IGNORECASE
    )
    return match.group(1).strip() if match else None


def extrair_bimestre(texto):
    match = re.search(r"(\d)[º°]?\s*bimestre", texto, re.IGNORECASE)
    return int(match.group(1)) if match else None

# =========================================================
# CONSULTA DE NOTAS (ROBUSTA)
# =========================================================
def consultar_notas(aluno_nome, disciplina=None, bimestre=None):
    df["aluno_norm"] = df["aluno"].apply(normalizar)
    df["disciplina_norm"] = df["disciplina"].apply(normalizar)

    partes_nome = normalizar(aluno_nome).split()

    candidatos = df.copy()
    for parte in partes_nome:
        candidatos = candidatos[candidatos["aluno_norm"].str.contains(parte)]

    if disciplina:
        candidatos = candidatos[
            candidatos["disciplina_norm"].str.contains(normalizar(disciplina))
        ]

    if candidatos.empty:
        return f"Nenhum aluno encontrado com o nome *{aluno_nome}*.", None

    # 🔹 UM ÚNICO ALUNO
    if len(candidatos) == 1:
        row = candidatos.iloc[0]
        nota = row.get(f"nota_{bimestre}bim", "Não lançada")

        ULTIMA_CONSULTA.update({
            "aluno": row["aluno"],
            "disciplina": row["disciplina"],
            "bimestre": bimestre,
            "nota": nota
        })

        menu = (
            "\n\n*O que deseja fazer agora?*\n"
            "1️ - Fazer outra consulta\n"
            "2️ - Gerar plano de aula para este aluno"
        )

        return (
            f"A nota do aluno *{row['aluno']}* em *{row['disciplina']}* "
            f"no {bimestre}º bimestre é: *{nota}*{menu}",
            None
        )

    # 🔹 MAIS DE UM ALUNO
    resposta = (
        f"Existem *{len(candidatos)} alunos* com o nome *{aluno_nome}* "
        f"em *{disciplina}* no *{bimestre}º bimestre*.\n\n"
        "*Escolha qual aluno deseja prosseguir:*\n"
    )

    opcoes = []
    for idx, row in enumerate(candidatos.itertuples(), start=1):
        nota = getattr(row, f"nota_{bimestre}bim", "Não lançada")
        resposta += f"{idx} - {row.aluno} | Nota: {nota}\n"
        opcoes.append(row)

    return resposta, opcoes

# =========================================================
# PLANO DE AULA
# =========================================================
def gerar_plano_personalizado(aluno, materia, bimestre, nota, plano_base):
    # O segredo está em pedir para ele PESQUISAR e VERIFICAR os links
    prompt = f"""
    Você é um professor e tutor educacional que auxilia docentes a organizar planos personalizados de aprendizagem.

    Seu papel é analisar o conteúdo curricular e identificar:
    1) O que o aluno deve aprender
    2) O que o aluno precisa saber antes para conseguir aprender esse conteúdo

    Aluno: {aluno}
    Disciplina: {materia}
    Bimestre: {bimestre}º
    Nota atual: {nota}

    O conteúdo curricular disponível é exclusivamente este:
    {plano_base}

    Gere um PLANO DE ESTUDO para o aluno contendo quatro seções:

    1. OBJETIVOS DE APRENDIZAGEM  
    2. CONTEÚDOS QUE O ALUNO DEVE ESTUDAR  
    3. TÓPICOS DE VÍDEO-AULAS PARA PESQUISA  
    4. MAPA DE PRÉ-REQUISITOS DE APRENDIZAGEM  

    O MAPA DE PRÉ-REQUISITOS deve explicar:
    - Quais conhecimentos o aluno precisa dominar antes de conseguir aprender os conteúdos acima
    - Esses pré-requisitos devem ser inferidos a partir do próprio plano_base

    REGRAS OBRIGATÓRIAS:
    - Não inclua estratégias de ensino
    - Não inclua avaliação
    - Não inclua atividades de sala
    - Não mencione professor ou escola
    - Não invente conteúdos fora do plano_base
    - Os pré-requisitos devem estar logicamente ligados aos conteúdos do plano_base

    
    Você deve pensar como professor, mas escrever exclusivamente para o aluno.
    """
    return llm.gerar_texto(prompt)

# =========================================================
# AGENTE PRINCIPAL
# =========================================================
def chat_agent_response(msg):
    msg_norm = normalizar(msg)

    # ---------------------------------------------
    # ESCOLHA DO ALUNO (1, 2, 3...)
    # ---------------------------------------------
    if msg.isdigit() and ULTIMAS_OPCOES:
        idx = int(msg) - 1

        if idx < 0 or idx >= len(ULTIMAS_OPCOES):
            return "Opção inválida. Escolha um número da lista.", None

        aluno = ULTIMAS_OPCOES[idx]
        bimestre = ULTIMA_CONSULTA["bimestre"]

        nota = getattr(aluno, f"nota_{bimestre}bim", "Não lançada")

        ULTIMA_CONSULTA.update({
            "aluno": aluno.aluno,
            "disciplina": aluno.disciplina,
            "bimestre": bimestre,
            "nota": nota
        })

        ULTIMAS_OPCOES.clear()

        menu = (
            "\n\n*O que deseja fazer agora?*\n"
            "1️ - Fazer outra consulta\n"
            "2️ - Gerar plano de aula para este aluno"
        )

        return f"Aluno *{aluno.aluno}* selecionado com sucesso.{menu}", None

    # ---------------------------------------------
    # CONSULTA DE NOTA
    # ---------------------------------------------
    if "nota" in msg_norm:
        aluno_nome = extrair_nome_spacy(msg)
        disciplina = extrair_disciplina(msg)
        bimestre = extrair_bimestre(msg)

        if not aluno_nome:
            return "Não consegui identificar o nome do aluno. Pode informar novamente?", None

        texto, opcoes = consultar_notas(aluno_nome, disciplina, bimestre)

        if opcoes:
            ULTIMAS_OPCOES.clear()
            ULTIMAS_OPCOES.extend(opcoes)
            ULTIMA_CONSULTA["bimestre"] = bimestre

        return texto, None

    # ---------------------------------------------
    # GERAR PLANO
    # ---------------------------------------------
    if msg.strip() == "2" or "plano de aula" in msg_norm:
        aluno = ULTIMA_CONSULTA["aluno"]

        if not aluno:
            return "Primeiro consulte a nota de um aluno.", None

        plano_base = obter_plano_base(
            ULTIMA_CONSULTA["bimestre"],
            ULTIMA_CONSULTA["disciplina"]
        )

        if not plano_base:
            return "Não encontrei o conteúdo base para essa matéria.", None

        plano = gerar_plano_personalizado(
            aluno,
            ULTIMA_CONSULTA["disciplina"],
            ULTIMA_CONSULTA["bimestre"],
            ULTIMA_CONSULTA["nota"],
            plano_base
        )

        pdf_path = gerar_pdf(plano)

        return (
            f"Plano de aula gerado para *{aluno}*. Estou enviando o PDF 📄",
            pdf_path
        )

    # ---------------------------------------------
    # CONVERSA LIVRE
    # ---------------------------------------------
    return llm.gerar_texto(msg), None
