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

ESCOLHER_MODELO = True  # Set to True to allow user to choose AI model
CHOSEN_PROVIDER = None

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
    "nota": None,
    "etapa_fluxo": None,  # Rastreia em qual etapa do fluxo estamos
    "dados_incompletos": {}  # Armazena dados parciais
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
# FUNÇÕES AUXILIARES PARA CONFIRMAÇOES
# =========================================================
def obter_disciplinas_unicas():
    """Retorna lista de disciplinas únicas no dataset"""
    return sorted(df["disciplina"].unique().tolist())

def obter_alunos_com_notas_baixas(limite=6.0):
    """Retorna alunos com média abaixo do limite"""
    df_copy = df.copy()
    for i in range(1, 5):
        df_copy[f"nota_{i}bim"] = pd.to_numeric(df_copy[f"nota_{i}bim"], errors='coerce')
    
    df_copy['media'] = df_copy[['nota_1bim', 'nota_2bim', 'nota_3bim', 'nota_4bim']].mean(axis=1)
    baixas = df_copy[df_copy['media'] < limite][['aluno', 'disciplina', 'media']].drop_duplicates()
    return baixas

def obter_alunos_por_turma(turma):
    """Retorna alunos de uma turma específica"""
    # Assumindo que há coluna de turma ou pode ser extraída
    return df[df['aluno'].str.contains(turma, case=False, na=False)].drop_duplicates('aluno')

def pedir_confirmacao_disciplina():
    """Retorna menu para escolher disciplina"""
    disciplinas = sorted(df["disciplina"].unique().tolist())
    resposta = "*Qual disciplina você deseja consultar?*\n\n"
    for idx, disc in enumerate(disciplinas, 1):
        resposta += f"{idx} - {disc}\n"
    return resposta, disciplinas

def pedir_confirmacao_bimestre():
    """Retorna menu para escolher bimestre"""
    resposta = "*Qual bimestre?*\n\n"
    resposta += "1 - 1º Bimestre\n"
    resposta += "2 - 2º Bimestre\n"
    resposta += "3 - 3º Bimestre\n"
    resposta += "4 - 4º Bimestre\n"
    return resposta

def pedir_confirmacao_ano_letivo():
    """Retorna menu para escolher ano letivo"""
    anos = sorted(df["ano_letivo"].unique().tolist(), reverse=True)
    resposta = "*Qual ano letivo?*\n\n"
    for idx, ano in enumerate(anos, 1):
        resposta += f"{idx} - {ano}\n"
    return resposta, anos

def pedir_confirmacao_turma():
    """Retorna menu para escolher turma"""
    turmas = sorted(df["turma"].unique().tolist())
    resposta = "*Qual turma?*\n\n"
    for idx, turma in enumerate(turmas, 1):
        resposta += f"{idx} - {turma}\n"
    return resposta, turmas

# =========================================================
# CONSULTA DE NOTAS (ROBUSTA)
# =========================================================
def consultar_notas(aluno_nome, disciplina=None, bimestre=None, ano_letivo=None, turma=None):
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

    if ano_letivo:
        candidatos = candidatos[candidatos["ano_letivo"] == ano_letivo]

    if turma:
        candidatos = candidatos[candidatos["turma"] == turma]

    if candidatos.empty:
        return f"Nenhum aluno encontrado com o nome *{aluno_nome}*.", None

    # 🔹 UM ÚNICO ALUNO
    if len(candidatos) == 1:
        row = candidatos.iloc[0]
        nota_raw = row.get(f"nota_{bimestre}bim")
        status = row.get("status", "")
        
        if pd.isna(nota_raw):
            if "(transferido)" in status.lower():
                nota = "Transferido"
            else:
                nota = "Não lançada"
        else:
            nota = nota_raw

        ULTIMA_CONSULTA.update({
            "aluno": row["aluno"],
            "disciplina": row["disciplina"],
            "bimestre": bimestre,
            "nota": nota,
            "ano_letivo": row["ano_letivo"],
            "turma": row["turma"]
        })

        return (
            f"A nota do aluno *{row['aluno']}* em *{row['disciplina']}* "
            f"no {bimestre}º bimestre é: *{nota}*",
            None
        )

    # 🔹 MAIS DE UM ALUNO
    resposta = (
        f"Encontrei *{len(candidatos)} alunos* com o nome *{aluno_nome}* "
        f"em *{disciplina}* no *{bimestre}º bimestre* do ano *{ano_letivo}* na turma *{turma}*.\n\n"
        "*Escolha qual aluno deseja prosseguir:*\n"
    )

    opcoes = []
    for idx, row in enumerate(candidatos.itertuples(), start=1):
        nota_raw = getattr(row, f"nota_{bimestre}bim")
        status = getattr(row, "status", "")
        
        if pd.isna(nota_raw):
            if "(transferido)" in status.lower():
                nota = "Transferido"
            else:
                nota = "Não lançada"
        else:
            nota = nota_raw
        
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
    global ULTIMA_CONSULTA, ULTIMAS_OPCOES, llm, CHOSEN_PROVIDER
    
    msg_norm = normalizar(msg)

    # Inicializar fluxo se não estiver definido
    if ULTIMA_CONSULTA.get("etapa_fluxo") is None:
        if ESCOLHER_MODELO and CHOSEN_PROVIDER is None:
            ULTIMA_CONSULTA["etapa_fluxo"] = "escolher_modelo"
            return "Qual modelo de IA deseja usar?\n1 - Gemini - gemini-3-flash-preview\n2 - Groq - llama-3.3-70b-versatile\n3 - OpenAI - gpt-4o-mini", None
        else:
            ULTIMA_CONSULTA["etapa_fluxo"] = "inicial"
            return "Deseja consultar notas dos alunos?\n1 - Sim\n2 - Não", None

    # =============================================
    # ESCOLHER MODELO DE IA
    # =============================================
    if ULTIMA_CONSULTA["etapa_fluxo"] == "escolher_modelo" and msg.isdigit():
        choice = int(msg)
        if choice == 1:
            CHOSEN_PROVIDER = "gemini"
        elif choice == 2:
            CHOSEN_PROVIDER = "groq"
        elif choice == 3:
            CHOSEN_PROVIDER = "openai"
        else:
            return "Opção inválida. Escolha 1, 2 ou 3.", None
        
        llm = get_llm_agent(CHOSEN_PROVIDER)
        ULTIMA_CONSULTA["etapa_fluxo"] = "inicial"
        return "Modelo selecionado. Deseja consultar notas dos alunos?\n1 - Sim\n2 - Não", None

    # =============================================
    # FLUXO CONVERSACIONAL
    # =============================================
    if ULTIMA_CONSULTA["etapa_fluxo"] == "inicial":
        if msg.strip() == "1":
            ULTIMA_CONSULTA["etapa_fluxo"] = "confirmando_disciplina"
            resposta, disciplinas = pedir_confirmacao_disciplina()
            return resposta, None
        elif msg.strip() == "2":
            ULTIMA_CONSULTA["etapa_fluxo"] = None
            return "Tudo bem, até logo!", None
        else:
            return "Escolha 1 para Sim ou 2 para Não.", None

    elif ULTIMA_CONSULTA["etapa_fluxo"] == "pedir_nome":
        aluno_nome = msg.strip()
        ULTIMA_CONSULTA["dados_incompletos"]["aluno"] = aluno_nome
        ULTIMA_CONSULTA["etapa_fluxo"] = "fazendo_consulta"
        
        # Fazer a consulta com todos os filtros
        ano_letivo = ULTIMA_CONSULTA.get("ano_letivo")
        turma = ULTIMA_CONSULTA.get("turma")
        disciplina = ULTIMA_CONSULTA.get("disciplina")
        bimestre = ULTIMA_CONSULTA.get("bimestre")
        
        texto, opcoes = consultar_notas(aluno_nome, disciplina, bimestre, ano_letivo, turma)
        
        if opcoes:
            ULTIMAS_OPCOES.clear()
            ULTIMAS_OPCOES.extend(opcoes)
            ULTIMA_CONSULTA["etapa_fluxo"] = "apos_nota"  # Para múltiplas opções, após seleção
        
        if not opcoes:
            ULTIMA_CONSULTA["etapa_fluxo"] = "apos_nota"
            texto += "\n\nDeseja gerar o plano de aula ou sair?\n\n1 - Gerar plano\n2 - Sair"
        
        return texto, None

    # =============================================
    # 1. ESCOLHA DO ALUNO (SELEÇÃO DE LISTA)
    # =============================================
    if msg.isdigit() and ULTIMAS_OPCOES:
        idx = int(msg) - 1

        if idx < 0 or idx >= len(ULTIMAS_OPCOES):
            return "Opção inválida. Escolha um número da lista.", None

        aluno = ULTIMAS_OPCOES[idx]
        bimestre = ULTIMA_CONSULTA["bimestre"]

        nota_raw = getattr(aluno, f"nota_{bimestre}bim")
        status = getattr(aluno, "status", "")
        
        if pd.isna(nota_raw):
            if "(transferido)" in status.lower():
                nota = "Transferido"
            else:
                nota = "Não lançada"
        else:
            nota = nota_raw

        ULTIMA_CONSULTA.update({
            "aluno": aluno.aluno,
            "disciplina": aluno.disciplina,
            "bimestre": bimestre,
            "nota": nota,
            "ano_letivo": aluno.ano_letivo,
            "turma": aluno.turma
        })

        ULTIMAS_OPCOES.clear()

        ULTIMA_CONSULTA["etapa_fluxo"] = "apos_nota"
        return (
            f"A nota do aluno *{aluno.aluno}* em *{aluno.disciplina}* "
            f"no {bimestre}º bimestre é: *{nota}*\n\n"
            "Deseja gerar o plano de aula ou sair?\n\n1 - Gerar plano\n2 - Sair",
            None
        )

    # =============================================
    # 2. CONFIRMAÇÃO DE DISCIPLINA
    # =============================================
    if ULTIMA_CONSULTA["etapa_fluxo"] == "confirmando_disciplina" and msg.isdigit():
        disciplinas = sorted(df["disciplina"].unique().tolist())
        idx = int(msg) - 1
        
        if 0 <= idx < len(disciplinas):
            ULTIMA_CONSULTA["disciplina"] = disciplinas[idx]
            ULTIMA_CONSULTA["etapa_fluxo"] = "confirmando_bimestre"
            resposta = pedir_confirmacao_bimestre()
            return resposta, None
        else:
            return "Opção inválida. Escolha novamente.", None

    # =============================================
    # 3. CONFIRMAÇÃO DE BIMESTRE
    # =============================================
    if ULTIMA_CONSULTA["etapa_fluxo"] == "confirmando_bimestre" and msg.isdigit():
        bim = int(msg)
        
        if 1 <= bim <= 4:
            ULTIMA_CONSULTA["bimestre"] = bim
            ULTIMA_CONSULTA["etapa_fluxo"] = "confirmando_ano_letivo"
            resposta, anos = pedir_confirmacao_ano_letivo()
            return resposta, None
        else:
            return "Bimestre inválido. Escolha entre 1 e 4.", None

    # =============================================
    # 4. CONFIRMAÇÃO DE ANO LETIVO
    # =============================================
    if ULTIMA_CONSULTA["etapa_fluxo"] == "confirmando_ano_letivo" and msg.isdigit():
        anos = sorted(df["ano_letivo"].unique().tolist(), reverse=True)
        idx = int(msg) - 1
        
        if 0 <= idx < len(anos):
            ULTIMA_CONSULTA["ano_letivo"] = anos[idx]
            ULTIMA_CONSULTA["etapa_fluxo"] = "confirmando_turma"
            resposta, turmas = pedir_confirmacao_turma()
            return resposta, None
        else:
            return "Opção inválida. Escolha novamente.", None

    # =============================================
    # 5. CONFIRMAÇÃO DE TURMA
    # =============================================
    if ULTIMA_CONSULTA["etapa_fluxo"] == "confirmando_turma" and msg.isdigit():
        turmas = sorted(df["turma"].unique().tolist())
        idx = int(msg) - 1
        
        if 0 <= idx < len(turmas):
            ULTIMA_CONSULTA["turma"] = turmas[idx]
            ULTIMA_CONSULTA["etapa_fluxo"] = "pedir_nome"
            return "Qual o nome completo do aluno?", None
        else:
            return "Opção inválida. Escolha novamente.", None

    if ULTIMA_CONSULTA["etapa_fluxo"] == "apos_nota":
        if msg.strip() == "1":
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

            ULTIMA_CONSULTA["etapa_fluxo"] = None
            CHOSEN_PROVIDER = None
            return (
                f"Plano de aula gerado para *{aluno}*. Aguarde um momento estou enviando o PDF...",
                pdf_path
            )
        elif msg.strip() == "2":
            ULTIMA_CONSULTA["etapa_fluxo"] = None
            CHOSEN_PROVIDER = None
            return "Até logo!", None
        else:
            return "Deseja gerar o plano de aula ou sair?\n\n1 - Gerar plano\n2 - Sair", None

    # =============================================
    # CONVERSA LIVRE (se não estiver no fluxo) - NÃO PERMITIDA
    # =============================================
    return "Por favor, inicie uma consulta de notas dos alunos.", None
