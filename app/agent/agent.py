"""
Agente conversacional com sessões isoladas por usuário (número de telefone).

Fluxo:
  [Escolher modelo] → Disciplina → Turma → Opção
    Opção 1: Aluno específico → busca por nome → bimestre → plano
    Opção 2: Listar com dificuldade (<6) → seleciona aluno → bimestre → plano
"""
import os
import re
import threading
import pandas as pd
import unidecode
from dotenv import load_dotenv

from app.agent.plano_base import obter_plano_base
from app.generate_pdf.generate_pdf import gerar_pdf
from app.agent.llm.factory import get_llm_agent
from app.agent.youtube_search import buscar_videos

load_dotenv()

# ── Configurações ──────────────────────────────────────────────────────────────
ESCOLHER_MODELO = True
NOTA_DIFICULDADE = 6.0
NOTAS_CSV = os.getenv("NOTAS_ALUNOS", "Notas_alunos.csv")

# CSV carregado uma única vez (read-only; seguro para múltiplos threads com GIL)
_df_notas: pd.DataFrame = pd.read_csv(NOTAS_CSV, encoding="utf-8")

# Sessões por usuário: phone → dict de estado
SESSIONS: dict[str, dict] = {}

# Um lock por usuário: mensagens do mesmo número são processadas uma de cada vez;
# usuários diferentes continuam em paralelo.
_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()

# Texto devolvido pelos agentes LLM (gemini/groq/openai) quando a API falha
ERRO_LLM = "Desculpe, ocorreu um erro ao gerar o plano de aula."
MSG_FALHA_LLM = (
    "Não consegui gerar o plano agora (o serviço de IA não respondeu).\n\n"
    "Aguarde alguns segundos e envie *{opcao}* para tentar novamente."
)
MSG_OCUPADO = "Ainda estou gerando o plano anterior. Aguarde, ele chegará em instantes."


# ── Helpers de normalização ────────────────────────────────────────────────────
def _norm(texto: str) -> str:
    return unidecode.unidecode(str(texto)).strip().lower()


# ── Gerenciamento de sessão ────────────────────────────────────────────────────
def _session(phone: str) -> dict:
    if phone not in SESSIONS:
        SESSIONS[phone] = {
            "etapa": None,
            "disciplina": None,
            "turma": None,
            "aluno": None,
            "bimestre": None,
            "nota": None,
            "llm": None,
            "lista_alunos": [],         # múltiplos matches ao buscar por nome
            "lista_dificuldades": [],   # alunos com nota < 6 na turma/disc
            "bims_opcoes": [],          # [(bim, nota)] apresentados para escolha
            "historico": [],            # histórico de mensagens para o LLM
        }
    return SESSIONS[phone]


def _reset(phone: str, manter_llm: bool = False):
    llm = SESSIONS.get(phone, {}).get("llm") if manter_llm else None
    SESSIONS.pop(phone, None)
    if llm:
        s = _session(phone)
        s["llm"] = llm


# ── Helpers de dados ───────────────────────────────────────────────────────────
def _disciplinas() -> list[str]:
    return sorted(_df_notas["disciplina"].unique().tolist())


def _turmas() -> list[str]:
    return sorted(_df_notas["turma"].unique().tolist())


def _menu(titulo: str, itens: list) -> str:
    linhas = [f"*{titulo}*", ""]
    for i, item in enumerate(itens, 1):
        linhas.append(f"{i} - {item}")
    return "\n".join(linhas)


def _buscar_aluno(nome: str, disciplina: str, turma: str) -> pd.DataFrame:
    df = _df_notas.copy()
    df["_a"] = df["aluno"].apply(_norm)
    df["_d"] = df["disciplina"].apply(_norm)

    mask = pd.Series(True, index=df.index)
    for parte in _norm(nome).split():
        mask &= df["_a"].str.contains(parte, na=False)
    mask &= df["_d"] == _norm(disciplina)
    mask &= df["turma"] == turma
    return df[mask]


def _bims_abaixo(row: pd.Series) -> list[tuple[int, float]]:
    """Bimestres com nota < NOTA_DIFICULDADE."""
    result = []
    for i in range(1, 5):
        val = pd.to_numeric(row.get(f"nota_{i}bim"), errors="coerce")
        if pd.notna(val) and val < NOTA_DIFICULDADE:
            result.append((i, float(val)))
    return result


def _bims_com_nota(row: pd.Series) -> list[tuple[int, float]]:
    """Todos os bimestres que têm nota lançada."""
    result = []
    for i in range(1, 5):
        val = pd.to_numeric(row.get(f"nota_{i}bim"), errors="coerce")
        if pd.notna(val):
            result.append((i, float(val)))
    return result


def _listar_com_dificuldade(disciplina: str, turma: str) -> list[dict]:
    df = _df_notas.copy()
    df["_d"] = df["disciplina"].apply(_norm)
    filtro = df[(df["_d"] == _norm(disciplina)) & (df["turma"] == turma)]

    resultado = []
    for _, row in filtro.iterrows():
        bims = _bims_abaixo(row)
        if bims:
            resultado.append({"aluno": row["aluno"], "bims": bims, "row": row})
    return sorted(resultado, key=lambda x: x["aluno"])


def _fmt_aluno_dificuldade(entrada: dict) -> str:
    bims_str = " | ".join(f"{b}º Bim: {n:.1f}" for b, n in entrada["bims"])
    return f"{entrada['aluno']} — {bims_str}"


# ── YouTube ────────────────────────────────────────────────────────────────────
def _inserir_links_youtube(plano: str, disciplina: str, bimestre: int) -> tuple[str, list[dict]]:
    """
    Substitui o conteúdo da seção 3 (TÓPICOS DE VÍDEO-AULAS) pelos links reais
    encontrados no YouTube. Retorna (plano_modificado, lista_de_videos).
    """
    linhas = plano.split("\n")
    idx_sec3 = None
    idx_sec4 = None

    for i, linha in enumerate(linhas):
        upper = linha.strip().upper()
        if idx_sec3 is None and ("VÍDEO" in upper or "VIDEO" in upper) and (
            "PESQUISA" in upper or "TÓPICO" in upper or "TOPICO" in upper
        ):
            idx_sec3 = i
            continue
        if idx_sec3 is not None and idx_sec4 is None:
            if re.search(r"\b4[.\-)]", upper) or "MAPA" in upper or "PRÉ-REQUISIT" in upper or "PRE-REQUISIT" in upper:
                idx_sec4 = i
                break

    if idx_sec3 is None:
        return plano, []

    sec3_end = idx_sec4 if idx_sec4 is not None else len(linhas)

    # Extrai tópicos que o LLM sugeriu para usar como queries
    topicos = []
    for linha in linhas[idx_sec3 + 1 : sec3_end]:
        clean = re.sub(r"^[-•*\d.)\s#]+", "", linha.strip()).strip()
        upper_c = clean.upper()
        if clean and len(clean) > 4 and "VÍDEO" not in upper_c and "VIDEO" not in upper_c:
            topicos.append(clean)

    # Busca no YouTube
    videos: list[dict] = []
    queries = topicos[:3] if topicos else [f"{disciplina} {bimestre}º bimestre"]
    for topico in queries:
        videos.extend(buscar_videos(f"{topico} {disciplina} aula", max_results=2))
        if len(videos) >= 4:
            break

    if not videos:
        videos = buscar_videos(f"{disciplina} {bimestre}º bimestre aula", max_results=3)

    videos = videos[:4]

    # Reconstrói a seção 3 com links reais
    header = linhas[idx_sec3]
    nova_sec3 = [header, ""]
    for j, v in enumerate(videos, 1):
        nova_sec3.append(f"{j}. {v['titulo']}")
        nova_sec3.append(f"   Canal: {v['canal']}")
        nova_sec3.append(f"   Link: {v['url']}")
        nova_sec3.append("")

    novo_plano = "\n".join(linhas[:idx_sec3] + nova_sec3 + linhas[sec3_end:])
    return novo_plano, videos


def _formatar_videos_chat(videos: list[dict]) -> str:
    if not videos:
        return ""
    linhas = ["\n\n*Video-aulas sugeridas:*"]
    for i, v in enumerate(videos, 1):
        linhas.append(f"{i}. {v['titulo']}")
        linhas.append(f"   {v['url']}")
    return "\n".join(linhas)


# ── Geração de plano ───────────────────────────────────────────────────────────
def _gerar_plano(session: dict) -> str:
    aluno = session["aluno"]
    disciplina = session["disciplina"]
    bimestre = session["bimestre"]
    nota = session["nota"]
    llm = session["llm"]

    conteudo = obter_plano_base(bimestre, disciplina, query_extra=aluno)
    bloco_conteudo = (
        f"\nConteúdo curricular disponível:\n{conteudo}"
        if conteudo
        else "\n(Sem conteúdo curricular cadastrado para essa disciplina.)"
    )

    # Privacidade (LGPD): o nome do aluno não é enviado ao provedor de LLM;
    # ele só aparece no PDF, gerado localmente.
    prompt = f"""Você é um professor e tutor educacional que auxilia docentes \
a organizar planos personalizados de aprendizagem.

Disciplina: {disciplina}
Bimestre: {bimestre}º
Nota atual: {nota:.1f}
{bloco_conteudo}

Gere um PLANO DE ESTUDO contendo EXATAMENTE estas quatro seções:

1. OBJETIVOS DE APRENDIZAGEM
2. CONTEÚDOS QUE O ALUNO DEVE ESTUDAR
3. TÓPICOS DE VÍDEO-AULAS PARA PESQUISA
4. MAPA DE PRÉ-REQUISITOS DE APRENDIZAGEM

O MAPA DE PRÉ-REQUISITOS explica quais conhecimentos o aluno precisa dominar \
antes dos conteúdos listados na seção 2.

REGRAS:
- Não inclua estratégias de ensino, avaliação ou atividades de sala
- Não mencione professor ou escola
- Se houver conteúdo curricular disponível, não invente tópicos fora dele
- Escreva exclusivamente para o aluno, tratando-o por "você", sem usar nome
"""

    session["historico"].append({"role": "user", "content": prompt})
    resposta = llm.gerar_texto_com_historico(session["historico"])
    if not resposta or resposta.strip() == ERRO_LLM:
        session["historico"].pop()  # descarta a tentativa para permitir repetir
        return None
    session["historico"].append({"role": "assistant", "content": resposta})
    return resposta


# ── Submáquinas reutilizáveis ──────────────────────────────────────────────────
def _apresentar_bimestres_dificuldade(session: dict) -> tuple[str, str | None]:
    """
    Para o caminho 'com dificuldade': auto-seleciona se só há 1 bimestre ruim,
    caso contrário apresenta menu de escolha.
    """
    bims = session["bims_opcoes"]

    if len(bims) == 1:
        bim, nota = bims[0]
        session["bimestre"] = bim
        session["nota"] = nota
        plano = _gerar_plano(session)
        if plano is None:
            # Único bimestre já selecionado: "1" no menu de bimestres repete a geração
            session["etapa"] = "confirmando_bimestre_plano"
            return MSG_FALHA_LLM.format(opcao="1"), None
        plano, videos = _inserir_links_youtube(plano, session["disciplina"], bim)
        pdf_path = gerar_pdf(plano, aluno=session["aluno"])
        session["etapa"] = "apos_plano"
        return (
            f"Plano gerado para *{session['aluno']}* — "
            f"{bim}º Bimestre (nota: {nota:.1f}).\n"
            "Aguarde, estou enviando o PDF...\n\n"
            "Deseja fazer outra consulta?\n\n1 - Sim\n2 - Não",
            pdf_path,
        )

    session["etapa"] = "confirmando_bimestre_plano"
    linhas = [f"*{session['aluno']}* — escolha o bimestre para o plano:\n"]
    for i, (b, n) in enumerate(bims, 1):
        linhas.append(f"{i} - {b}º Bimestre (nota: {n:.1f})")
    return "\n".join(linhas), None


def _processar_aluno_encontrado(row: pd.Series, session: dict) -> tuple[str, str | None]:
    """
    Após identificar o aluno, calcula dificuldades e retorna a resposta completa:
    - Sem dificuldades → menu com todos os bimestres (nunca auto-gera)
    - Com dificuldade  → delega para _apresentar_bimestres_dificuldade
    """
    session["aluno"] = row["aluno"]

    bims_ruim = _bims_abaixo(row)
    todos_bims = _bims_com_nota(row)
    notas_resumo = " | ".join(f"{b}º Bim: {n:.1f}" for b, n in todos_bims) or "Sem notas"

    if not bims_ruim:
        session["bims_opcoes"] = todos_bims
        session["etapa"] = "confirmando_bimestre_plano"
        linhas = [
            f"*{row['aluno']}*",
            f"Notas: {notas_resumo}",
            "",
            "Sem dificuldades (notas acima de 6.0).",
            "",
            "*Para qual bimestre deseja gerar o plano?*",
            "",
        ]
        for i, (b, n) in enumerate(todos_bims, 1):
            linhas.append(f"{i} - {b}º Bimestre (nota: {n:.1f})")
        return "\n".join(linhas), None

    session["bims_opcoes"] = bims_ruim
    return _apresentar_bimestres_dificuldade(session)


# ── Agente principal ───────────────────────────────────────────────────────────
def chat_agent_response(msg: str, phone: str = "default") -> tuple[str, str | None]:
    """
    Ponto de entrada thread-safe. Se o mesmo usuário enviar outra mensagem
    enquanto a anterior ainda é processada (ex.: geração do plano), ela é
    ignorada com um aviso, evitando planos/PDFs duplicados.
    """
    with _LOCKS_GUARD:
        lock = _LOCKS.setdefault(phone, threading.Lock())
    if not lock.acquire(blocking=False):
        return MSG_OCUPADO, None
    try:
        return _processar_mensagem(msg, phone)
    finally:
        lock.release()


def _processar_mensagem(msg: str, phone: str) -> tuple[str, str | None]:
    session = _session(phone)
    etapa = session["etapa"]
    txt = msg.strip()

    # ── Início de sessão ───────────────────────────────────────────────────────
    if etapa is None:
        if ESCOLHER_MODELO and session["llm"] is None:
            session["etapa"] = "escolher_modelo"
            return (
                "Olá! Qual modelo de IA deseja usar?\n\n"
                "1 - Gemini\n"
                "2 - Groq (LLaMA)\n"
                "3 - OpenAI (GPT)",
                None,
            )
        if session["llm"] is None:
            session["llm"] = get_llm_agent()
        session["etapa"] = "inicial"
        return "Deseja consultar alunos?\n\n1 - Sim\n2 - Não", None

    # ── Escolha do modelo ──────────────────────────────────────────────────────
    if etapa == "escolher_modelo":
        mapa = {"1": "gemini", "2": "groq", "3": "openai"}
        if txt not in mapa:
            return "Opção inválida. Escolha 1, 2 ou 3.", None
        session["llm"] = get_llm_agent(mapa[txt])
        session["etapa"] = "inicial"
        return "Modelo selecionado!\n\nDeseja consultar alunos?\n\n1 - Sim\n2 - Não", None

    # ── Inicial ────────────────────────────────────────────────────────────────
    if etapa == "inicial":
        if txt == "1":
            session["etapa"] = "confirmando_disciplina"
            return _menu("Qual disciplina?", _disciplinas()), None
        if txt == "2":
            _reset(phone)
            return "Até logo!", None
        return "Escolha *1* para Sim ou *2* para Não.", None

    # ── Disciplina ─────────────────────────────────────────────────────────────
    if etapa == "confirmando_disciplina":
        if not txt.isdigit():
            return "Por favor, informe o número da opção.", None
        disciplinas = _disciplinas()
        idx = int(txt) - 1
        if not (0 <= idx < len(disciplinas)):
            return "Opção inválida. Escolha novamente.", None
        session["disciplina"] = disciplinas[idx]
        session["etapa"] = "confirmando_turma"
        return _menu("Qual turma?", _turmas()), None

    # ── Turma ──────────────────────────────────────────────────────────────────
    if etapa == "confirmando_turma":
        if not txt.isdigit():
            return "Por favor, informe o número da opção.", None
        turmas = _turmas()
        idx = int(txt) - 1
        if not (0 <= idx < len(turmas)):
            return "Opção inválida. Escolha novamente.", None
        session["turma"] = turmas[idx]
        session["etapa"] = "confirmando_opcao"
        disc = session["disciplina"]
        turma = session["turma"]
        return (
            f"Disciplina: *{disc}* | Turma: *{turma}*\n\n"
            "O que deseja fazer?\n\n"
            "1 - Gerar plano para um aluno específico\n"
            "2 - Listar alunos com dificuldade (nota < 6.0)",
            None,
        )

    # ── Opção principal ────────────────────────────────────────────────────────
    if etapa == "confirmando_opcao":
        if txt == "1":
            session["etapa"] = "pedir_nome"
            return "Qual o nome completo do aluno?", None

        if txt == "2":
            lista = _listar_com_dificuldade(session["disciplina"], session["turma"])
            if not lista:
                return (
                    f"Nenhum aluno com nota abaixo de {NOTA_DIFICULDADE:.0f} em "
                    f"*{session['disciplina']}* / *{session['turma']}*.\n\n"
                    "O que deseja fazer?\n\n"
                    "1 - Gerar plano para um aluno específico\n"
                    "2 - Listar alunos com dificuldade (nota < 6.0)",
                    None,
                )
            session["lista_dificuldades"] = lista
            session["etapa"] = "listando_dificuldades"
            linhas = [
                f"*Alunos com dificuldade em {session['disciplina']} — {session['turma']}:*",
                "",
            ]
            for i, entrada in enumerate(lista, 1):
                linhas.append(f"{i} - {_fmt_aluno_dificuldade(entrada)}")
            linhas += ["", "Escolha um aluno para gerar o plano:"]
            return "\n".join(linhas), None

        return "Escolha *1* ou *2*.", None

    # ── Pedir nome (aluno específico) ──────────────────────────────────────────
    if etapa == "pedir_nome":
        if len(txt) < 2:
            return "Por favor, informe o nome do aluno.", None
        encontrados = _buscar_aluno(txt, session["disciplina"], session["turma"])
        if encontrados.empty:
            return (
                f"Nenhum aluno encontrado com o nome *{txt}* em "
                f"*{session['disciplina']}* / *{session['turma']}*.\n\n"
                "Tente novamente com o nome (pode ser parcial):",
                None,
            )
        if len(encontrados) > 1:
            session["lista_alunos"] = [row for _, row in encontrados.iterrows()]
            session["etapa"] = "selecionando_aluno"
            linhas = [f"Encontrei *{len(encontrados)} alunos*. Escolha:\n"]
            for i, (_, row) in enumerate(encontrados.iterrows(), 1):
                linhas.append(f"{i} - {row['aluno']}")
            return "\n".join(linhas), None

        row = encontrados.iloc[0]
        return _processar_aluno_encontrado(row, session)

    # ── Selecionar aluno (ambiguidade de nome) ─────────────────────────────────
    if etapa == "selecionando_aluno":
        if not txt.isdigit():
            return "Informe o número do aluno.", None
        lista = session["lista_alunos"]
        idx = int(txt) - 1
        if not (0 <= idx < len(lista)):
            return "Opção inválida.", None
        row = lista[idx]
        return _processar_aluno_encontrado(row, session)

    # ── Selecionar aluno da lista de dificuldades ──────────────────────────────
    if etapa == "listando_dificuldades":
        if not txt.isdigit():
            return "Informe o número do aluno.", None
        lista = session["lista_dificuldades"]
        idx = int(txt) - 1
        if not (0 <= idx < len(lista)):
            return "Opção inválida.", None
        entrada = lista[idx]
        session["aluno"] = entrada["aluno"]
        session["bims_opcoes"] = entrada["bims"]
        return _apresentar_bimestres_dificuldade(session)

    # ── Confirmar bimestre para o plano ───────────────────────────────────────
    if etapa == "confirmando_bimestre_plano":
        if not txt.isdigit():
            return "Informe o número do bimestre.", None
        bims = session["bims_opcoes"]
        idx = int(txt) - 1
        if not (0 <= idx < len(bims)):
            return "Opção inválida.", None
        bim, nota = bims[idx]
        session["bimestre"] = bim
        session["nota"] = nota
        plano = _gerar_plano(session)
        if plano is None:
            return MSG_FALHA_LLM.format(opcao=txt), None  # etapa mantida
        plano, videos = _inserir_links_youtube(plano, session["disciplina"], bim)
        pdf_path = gerar_pdf(plano, aluno=session["aluno"])
        session["etapa"] = "apos_plano"
        return (
            f"Plano gerado para *{session['aluno']}* — "
            f"{bim}º Bimestre (nota: {nota:.1f}).\n"
            "Aguarde, estou enviando o PDF...\n\n"
            "Deseja fazer outra consulta?\n\n1 - Sim\n2 - Não",
            pdf_path,
        )

    # ── Pós plano ──────────────────────────────────────────────────────────────
    if etapa == "apos_plano":
        if txt == "1":
            _reset(phone, manter_llm=True)
            s = _session(phone)
            s["etapa"] = "inicial"
            return "Deseja consultar alunos?\n\n1 - Sim\n2 - Não", None
        if txt == "2":
            _reset(phone)
            return "Até logo!", None
        return "Escolha *1* para continuar ou *2* para sair.", None

    # Fallback
    _reset(phone)
    return "Sessão encerrada. Envie qualquer mensagem para começar novamente.", None
