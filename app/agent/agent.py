import pandas as pd
import os
import json
import re
import unidecode
from datetime import datetime, timedelta
from dotenv import load_dotenv
from thefuzz import fuzz, process

from app.agent.plano_base import obter_plano_base
from app.generate_pdf.generate_pdf import gerar_pdf
from app.agent.llm.factory import get_llm_agent

# =========================================================
# SETUP
# =========================================================
load_dotenv()
llm = get_llm_agent()

NOTAS_CSV = os.getenv("NOTAS_ALUNOS")
df = pd.read_csv(NOTAS_CSV)
df.columns = df.columns.str.strip()

# Memória global da sessão
ULTIMA_CONSULTA = {"aluno": None, "disciplina": None, "bimestre": None, "nota": None, "timestamp": None}
ULTIMAS_OPCOES = []
TEMPO_EXPIRACAO_MINUTOS = 10 

# =========================================================
# 1. UTILITÁRIOS E SESSÃO (DEFINIDOS PRIMEIRO)
# =========================================================

def normalizar(texto):
    if not texto or pd.isna(texto): return ""
    return unidecode.unidecode(str(texto)).strip().lower()

def verificar_limpeza_sessao():
    """Limpa a memória se o usuário ficar muito tempo sem interagir."""
    global ULTIMA_CONSULTA, ULTIMAS_OPCOES
    if ULTIMA_CONSULTA["timestamp"]:
        agora = datetime.now()
        if agora - ULTIMA_CONSULTA["timestamp"] > timedelta(minutes=TEMPO_EXPIRACAO_MINUTOS):
            ULTIMA_CONSULTA = {"aluno": None, "disciplina": None, "bimestre": None, "nota": None, "timestamp": None}
            ULTIMAS_OPCOES.clear()
            print("Sessão expirada e limpa por inatividade.")

def extrair_dados_com_llm(mensagem, contexto=""):
    """O Agente identifica se é uma consulta simples ou análise (baixa, média, etc)."""
    prompt = f"""
    {contexto}
    Extraia os dados da frase: "{mensagem}"
    Não gere resposta grandes e não fuja do que você foi solicitado. lembre-se que vc vai apenas auxiliar nessa parte de extração de dados apenas.
    Responda APENAS um JSON:
    {{
        "aluno": "nome ou null",
        "bimestre": número (1, 2, 3, 4) ou null,
        "disciplina": "matéria ou null",
        "intencao": "nota_especifica", "nota_baixa", "nota_alta", "media", "situacao" ou "conversa"
    }}
    """
    try:
        resposta = llm.gerar_texto(prompt)
        json_str = re.sub(r'```json|```', '', resposta).strip()
        return json.loads(json_str)
    except:
        return None

# =========================================================
# 2. LÓGICA DE ANÁLISE DE DADOS
# =========================================================

def realizar_analise_dados(aluno_row, intencao):
    """Calcula médias, identifica notas extremas e situação acadêmica."""
    notas = {
        1: pd.to_numeric(aluno_row.get('nota_1bim'), errors='coerce'),
        2: pd.to_numeric(aluno_row.get('nota_2bim'), errors='coerce'),
        3: pd.to_numeric(aluno_row.get('nota_3bim'), errors='coerce'),
        4: pd.to_numeric(aluno_row.get('nota_4bim'), errors='coerce')
    }
    notas_validas = {k: v for k, v in notas.items() if not pd.isna(v)}
    
    if not notas_validas:
        return "Ainda não há notas lançadas para este registro.", None, None

    if intencao == "nota_baixa":
        bim = min(notas_validas, key=notas_validas.get)
        valor = notas_validas[bim]
        msg = f"A nota mais baixa de *{aluno_row['aluno']}* foi **{valor}** ({bim}º bim)."
    elif intencao == "nota_alta":
        bim = max(notas_validas, key=notas_validas.get)
        valor = notas_validas[bim]
        msg = f"A maior nota de *{aluno_row['aluno']}* foi **{valor}** ({bim}º bim)."
    elif intencao == "media":
        valor = sum(notas_validas.values()) / len(notas_validas)
        msg = f"A média de *{aluno_row['aluno']}* em *{aluno_row['disciplina']}* é **{valor:.1f}**."
        bim = max(notas_validas.keys())
    elif intencao == "situacao":
        media = sum(notas_validas.values()) / len(notas_validas)
        status = "Aprovado(a)" if media >= 6.0 else "em Recuperação"
        msg = f"Situação de *{aluno_row['aluno']}*: **{status}** (Média: {media:.1f})."
        bim, valor = max(notas_validas.items())
    else:
        bim, valor = max(notas_validas.items())
        msg = f"Nota atual: {valor} ({bim}º bim)."

    return msg, bim, valor

# =========================================================
# 3. CONSULTA DE NOTAS
# =========================================================

def consultar_notas(aluno_nome, disciplina=None, bimestre=1, intencao="nota_especifica"):
    df["aluno_norm"] = df["aluno"].apply(normalizar)
    df["disciplina_norm"] = df["disciplina"].apply(normalizar)
    
    lista_nomes = df["aluno"].unique().tolist()
    resultados = process.extract(aluno_nome, lista_nomes, scorer=fuzz.token_set_ratio, limit=5)
    nomes_validos = [res[0] for res in resultados if res[1] > 70]
    
    if not nomes_validos:
        return f"Não encontrei ninguém chamado *{aluno_nome}*.", None

    candidatos = df[df["aluno"].isin(nomes_validos)].copy()
    if disciplina:
        candidatos = candidatos[candidatos["disciplina_norm"].str.contains(normalizar(disciplina))]

    if candidatos.empty:
        return f"Não encontrei a disciplina *{disciplina}* para este aluno.", None

    # Caso precise de seleção
    if len(candidatos) > 1 or resultados[0][1] < 95:
        resposta = "Encontrei esses alunos, qual deles você deseja?\n\n"
        opcoes = []
        for idx, row in enumerate(candidatos.itertuples(), start=1):
            opcoes.append(row)
            resposta += f"{idx} - {row.aluno} | {row.disciplina}\n"
        return resposta, opcoes

    # Resultado Único - Processa a Intenção
    row = candidatos.iloc[0]
    
    if intencao == "nota_especifica":
        bim = bimestre or 1
        valor = row.get(f"nota_{bim}bim")
        nota_final = "Não lançada" if pd.isna(valor) else valor
        msg = f"A nota de *{row['aluno']}* em *{row['disciplina']}* ({bim}º bim) é: *{nota_final}*"
    else:
        msg, bim, valor = realizar_analise_dados(row, intencao)
        nota_final = valor

    ULTIMA_CONSULTA.update({
        "aluno": row["aluno"], "disciplina": row["disciplina"],
        "bimestre": bim, "nota": nota_final, "timestamp": datetime.now()
    })

    return f"{msg}\n\n1️ - Nova consulta\n2️ - Gerar plano de aula", None

# =========================================================
# 4. AGENTE PRINCIPAL
# =========================================================

def chat_agent_response(msg):
    global ULTIMAS_OPCOES, ULTIMA_CONSULTA
    
    # Chama a função de limpeza (agora definida acima)
    verificar_limpeza_sessao()
    
    msg_clean = str(msg).strip().lower()
    ULTIMA_CONSULTA["timestamp"] = datetime.now()

    # Opção 2: Gerar Plano
    if msg_clean == "2" or "gerar plano" in msg_clean:
        if ULTIMA_CONSULTA["aluno"] and ULTIMA_CONSULTA["nota"]:
            plano_base = obter_plano_base(ULTIMA_CONSULTA["bimestre"], ULTIMA_CONSULTA["disciplina"])
            prompt_plano = f"Crie um plano de estudo para {ULTIMA_CONSULTA['aluno']} em {ULTIMA_CONSULTA['disciplina']}. Nota: {ULTIMA_CONSULTA['nota']}."
            texto_plano = llm.gerar_texto(prompt_plano)
            return f" Plano gerado!", gerar_pdf(texto_plano)
        return "Consulte um aluno primeiro.", None

    # Seleção de lista
    if msg_clean.isdigit() and ULTIMAS_OPCOES:
        idx = int(msg_clean) - 1
        if 0 <= idx < len(ULTIMAS_OPCOES):
            aluno = ULTIMAS_OPCOES[idx]
            return consultar_notas(aluno.aluno, aluno.disciplina, ULTIMA_CONSULTA.get("bimestre") or 1)

    # Contexto e Inteligência
    contexto = f"Estamos falando de {ULTIMA_CONSULTA['aluno']} em {ULTIMA_CONSULTA['disciplina']}." if ULTIMA_CONSULTA["aluno"] else ""
    dados = extrair_dados_com_llm(msg, contexto)

    if dados and dados.get("intencao") not in ["conversa", None]:
        nome = dados.get("aluno") if dados.get("aluno") != "null" else ULTIMA_CONSULTA["aluno"]
        disc = dados.get("disciplina") if dados.get("disciplina") != "null" else ULTIMA_CONSULTA["disciplina"]
        
        if nome:
            texto, opcoes = consultar_notas(nome, disc, dados.get("bimestre"), dados["intencao"])
            if opcoes: ULTIMAS_OPCOES = opcoes
            return texto, None

    return llm.gerar_texto(f"{contexto}\nUsuário: {msg}"), None