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
import traceback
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

# Limite de caracteres do conteúdo curricular enviado ao LLM. O plano gratuito
# da Groq tem limite baixo de tokens por minuto; prompts muito grandes são
# recusados (erro 413/429) e o plano não é gerado.
MAX_CHARS_CONTEUDO = 6000

# Texto devolvido pelos agentes LLM (gemini/groq/openai) quando a API falha
ERRO_LLM = "Desculpe, ocorreu um erro ao gerar o plano de aula."

# Comandos aceitos em qualquer etapa da conversa
DICA_COMANDOS = "Envie *menu* para recomeçar, *modelo* para trocar a IA ou *sair* para encerrar."

MSG_FALHA_LLM = (
    "Não consegui gerar o plano agora: {motivo}\n\n"
    "O que você pode fazer:\n"
    "{dica_repetir}"
    "• Envie *modelo* para escolher outra IA e continuar daqui;\n"
    "• Envie *menu* para recomeçar."
)
# Motivo exibido ao usuário conforme o tipo de erro do LLM (ver llm/base.py)
MOTIVOS_FALHA_LLM = {
    "chave": "a chave de acesso da {ia} está inválida ou expirou. "
             "Avise o responsável pelo sistema para atualizá-la.",
    "limite": "o limite de uso gratuito da {ia} foi atingido no momento.",
    "indisponivel": "o serviço da {ia} está sobrecarregado ou fora do ar no momento.",
    "modelo": "o modelo configurado da {ia} não está mais disponível. "
              "Avise o responsável pelo sistema.",
}
MOTIVO_PADRAO = "o serviço da {ia} não respondeu."
# Erros que podem passar sozinhos: vale sugerir repetir
ERROS_TEMPORARIOS = {"limite", "indisponivel", "outro", None}


def _msg_falha_llm(llm, opcao: str) -> str:
    ia = getattr(llm, "nome", None)
    if not isinstance(ia, str):
        ia = "IA"
    tipo = getattr(llm, "ultimo_erro", None)
    if not isinstance(tipo, str):
        tipo = None
    motivo = MOTIVOS_FALHA_LLM.get(tipo, MOTIVO_PADRAO).format(ia=ia)
    dica = (
        f"• Aguarde cerca de 1 minuto e envie *{opcao}* para tentar novamente;\n"
        if tipo in ERROS_TEMPORARIOS else ""
    )
    return MSG_FALHA_LLM.format(motivo=motivo, dica_repetir=dica)
MSG_FALHA_PDF = (
    "O plano foi gerado, mas houve um problema ao montar o arquivo PDF.\n\n"
    "Envie *{opcao}* para tentar novamente ou *menu* para recomeçar."
)
MSG_ERRO_INTERNO = (
    "Ops, aconteceu um erro inesperado ao processar sua mensagem.\n\n"
    "Tente enviar a mesma resposta de novo. Se o erro continuar, envie *menu* "
    "para recomeçar a consulta."
)
MSG_OCUPADO = "Ainda estou gerando o plano anterior. Aguarde, ele chegará em instantes."
MSG_MENU_MODELO = (
    "Qual modelo de IA deseja usar?\n\n"
    "1 - Gemini\n"
    "2 - Groq (GPT-OSS)\n"
    "3 - OpenAI (GPT)"
)
MSG_INICIAL = "Deseja consultar alunos?\n\n1 - Sim\n2 - Não"
MSG_ATE_LOGO = "Até logo! Quando precisar, é só enviar qualquer mensagem para começar de novo."

CMD_MENU = {"menu", "inicio", "reiniciar", "recomecar", "voltar"}
CMD_SAIR = {"sair", "cancelar", "encerrar", "tchau"}
CMD_MODELO = {"modelo", "trocar modelo", "trocar ia", "mudar modelo"}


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


def _opcoes_bimestres(session: dict) -> str:
    return "\n".join(
        f"{i} - {b}º Bimestre (nota: {n:.1f})"
        for i, (b, n) in enumerate(session.get("bims_opcoes") or [], 1)
    )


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

    # Remove vídeos repetidos (a mesma aula pode aparecer para tópicos diferentes)
    unicos, vistos = [], set()
    for v in videos:
        if v["url"] not in vistos:
            vistos.add(v["url"])
            unicos.append(v)
    videos = unicos[:4]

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
    if conteudo and len(conteudo) > MAX_CHARS_CONTEUDO:
        conteudo = conteudo[:MAX_CHARS_CONTEUDO].rsplit("\n", 1)[0]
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

    # Cada plano é independente: não reenviamos planos anteriores ao LLM,
    # o que dobraria o tamanho do prompt (e o consumo de cota) a cada consulta.
    historico = [{"role": "user", "content": prompt}]
    resposta = llm.gerar_texto_com_historico(historico)
    if not resposta or resposta.strip() == ERRO_LLM:
        return None
    historico.append({"role": "assistant", "content": resposta})
    session["historico"] = historico
    return resposta


def _finalizar_plano(session: dict, opcao_repetir: str) -> tuple[str, str | None]:
    """
    Gera o plano no LLM, insere os vídeos e monta o PDF.
    Em caso de falha, mantém a etapa de escolha do bimestre para o usuário repetir.
    """
    bim, nota = session["bimestre"], session["nota"]
    session["etapa"] = "confirmando_bimestre_plano"

    plano = _gerar_plano(session)
    if plano is None:
        return _msg_falha_llm(session["llm"], opcao_repetir), None

    try:
        plano, _ = _inserir_links_youtube(plano, session["disciplina"], bim)
    except Exception:
        # Sem vídeos o plano continua útil; não interrompe o fluxo
        print(f"Erro ao buscar vídeos:\n{traceback.format_exc()}")

    try:
        pdf_path = gerar_pdf(plano, aluno=session["aluno"])
    except Exception:
        print(f"Erro ao gerar PDF:\n{traceback.format_exc()}")
        return MSG_FALHA_PDF.format(opcao=opcao_repetir), None

    session["etapa"] = "apos_plano"
    return (
        f"Plano gerado para *{session['aluno']}* — "
        f"{bim}º Bimestre (nota: {nota:.1f}).\n"
        "Aguarde, estou enviando o PDF...\n\n"
        "Deseja fazer outra consulta?\n\n1 - Sim\n2 - Não",
        pdf_path,
    )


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
        # Único bimestre: "1" no menu de bimestres repete a geração em caso de falha
        return _finalizar_plano(session, opcao_repetir="1")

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
        return _processar_mensagem(msg or "", phone)
    except Exception:
        # Nunca deixa o usuário sem resposta: registra o erro e orienta o próximo passo
        print(f"Erro no agente (sessão {phone}):\n{traceback.format_exc()}")
        return MSG_ERRO_INTERNO, None
    finally:
        lock.release()


def _criar_llm(provider: str | None = None):
    """Cria o agente LLM; devolve None se o provedor não puder ser iniciado (ex.: sem chave)."""
    try:
        return get_llm_agent(provider)
    except Exception as e:
        print(f"Não foi possível iniciar o LLM '{provider}': {e}")
        return None


def _comando_global(txt: str, phone: str, session: dict) -> tuple[str, str | None] | None:
    """Comandos aceitos em qualquer etapa: menu, sair, modelo."""
    cmd = _norm(txt)
    if cmd in CMD_SAIR:
        _reset(phone)
        return MSG_ATE_LOGO, None
    if cmd in CMD_MENU:
        _reset(phone, manter_llm=True)
        return _processar_mensagem("", phone)
    if cmd in CMD_MODELO:
        if session["etapa"] != "escolher_modelo":
            session["etapa_retorno"] = session["etapa"]
        session["etapa"] = "escolher_modelo"
        return MSG_MENU_MODELO, None
    return None


def _processar_mensagem(msg: str, phone: str) -> tuple[str, str | None]:
    session = _session(phone)
    txt = msg.strip()

    if txt:
        resposta_cmd = _comando_global(txt, phone, session)
        if resposta_cmd is not None:
            return resposta_cmd
    etapa = session["etapa"]

    # ── Início de sessão ───────────────────────────────────────────────────────
    if etapa is None:
        if ESCOLHER_MODELO and session["llm"] is None:
            session["etapa"] = "escolher_modelo"
            return (
                "Olá! Sou o assistente de planos de estudo.\n"
                f"_Dica: {DICA_COMANDOS}_\n\n" + MSG_MENU_MODELO,
                None,
            )
        if session["llm"] is None:
            session["llm"] = _criar_llm()
        session["etapa"] = "inicial"
        return MSG_INICIAL, None

    # ── Escolha do modelo ──────────────────────────────────────────────────────
    if etapa == "escolher_modelo":
        mapa = {"1": "gemini", "2": "groq", "3": "openai"}
        if txt not in mapa:
            return "Opção inválida. Responda com *1*, *2* ou *3*.\n\n" + MSG_MENU_MODELO, None
        llm = _criar_llm(mapa[txt])
        if llm is None:
            return (
                "Esse modelo não está disponível no momento (verifique a chave da API no .env).\n"
                "Escolha outro:\n\n" + MSG_MENU_MODELO,
                None,
            )
        session["llm"] = llm
        retorno = session.pop("etapa_retorno", None)
        if retorno and retorno not in ("escolher_modelo", "inicial"):
            # Trocou de modelo no meio da consulta: continua de onde parou
            session["etapa"] = retorno
            if retorno == "confirmando_bimestre_plano":
                return (
                    "Modelo alterado! Continuando a consulta.\n\n"
                    "Envie o número do bimestre para gerar o plano:\n\n"
                    + _opcoes_bimestres(session),
                    None,
                )
            return "Modelo alterado! Continue respondendo a última pergunta.", None
        session["etapa"] = "inicial"
        return "Modelo selecionado!\n\n" + MSG_INICIAL, None

    # ── Inicial ────────────────────────────────────────────────────────────────
    if etapa == "inicial":
        if txt == "1":
            session["etapa"] = "confirmando_disciplina"
            return _menu("Qual disciplina?", _disciplinas()), None
        if txt == "2":
            _reset(phone)
            return MSG_ATE_LOGO, None
        return "Não entendi. Escolha *1* para Sim ou *2* para Não.", None

    # ── Disciplina ─────────────────────────────────────────────────────────────
    if etapa == "confirmando_disciplina":
        disciplinas = _disciplinas()
        idx = int(txt) - 1 if txt.isdigit() else -1
        if not (0 <= idx < len(disciplinas)):
            return "Opção inválida. Responda com o número da disciplina:\n\n" + _menu("Qual disciplina?", disciplinas), None
        session["disciplina"] = disciplinas[idx]
        session["etapa"] = "confirmando_turma"
        return _menu("Qual turma?", _turmas()), None

    # ── Turma ──────────────────────────────────────────────────────────────────
    if etapa == "confirmando_turma":
        turmas = _turmas()
        idx = int(txt) - 1 if txt.isdigit() else -1
        if not (0 <= idx < len(turmas)):
            return "Opção inválida. Responda com o número da turma:\n\n" + _menu("Qual turma?", turmas), None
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

        return (
            "Não entendi. Escolha:\n\n"
            "1 - Gerar plano para um aluno específico\n"
            "2 - Listar alunos com dificuldade (nota < 6.0)",
            None,
        )

    # ── Pedir nome (aluno específico) ──────────────────────────────────────────
    if etapa == "pedir_nome":
        if len(txt) < 2:
            return "Por favor, informe o nome do aluno.", None
        encontrados = _buscar_aluno(txt, session["disciplina"], session["turma"])
        if encontrados.empty:
            return (
                f"Nenhum aluno encontrado com o nome *{txt}* em "
                f"*{session['disciplina']}* / *{session['turma']}*.\n\n"
                "Tente novamente com o nome (pode ser parcial) ou envie *menu* para recomeçar:",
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
        lista = session["lista_alunos"]
        idx = int(txt) - 1 if txt.isdigit() else -1
        if not (0 <= idx < len(lista)):
            return f"Opção inválida. Responda com um número de 1 a {len(lista)}.", None
        row = lista[idx]
        return _processar_aluno_encontrado(row, session)

    # ── Selecionar aluno da lista de dificuldades ──────────────────────────────
    if etapa == "listando_dificuldades":
        lista = session["lista_dificuldades"]
        idx = int(txt) - 1 if txt.isdigit() else -1
        if not (0 <= idx < len(lista)):
            return f"Opção inválida. Responda com um número de 1 a {len(lista)}.", None
        entrada = lista[idx]
        session["aluno"] = entrada["aluno"]
        session["bims_opcoes"] = entrada["bims"]
        return _apresentar_bimestres_dificuldade(session)

    # ── Confirmar bimestre para o plano ───────────────────────────────────────
    if etapa == "confirmando_bimestre_plano":
        bims = session["bims_opcoes"]
        idx = int(txt) - 1 if txt.isdigit() else -1
        if not (0 <= idx < len(bims)):
            return "Opção inválida. Responda com o número do bimestre:\n\n" + _opcoes_bimestres(session), None
        bim, nota = bims[idx]
        session["bimestre"] = bim
        session["nota"] = nota
        return _finalizar_plano(session, opcao_repetir=txt)

    # ── Pós plano ──────────────────────────────────────────────────────────────
    if etapa == "apos_plano":
        if txt == "1":
            _reset(phone, manter_llm=True)
            s = _session(phone)
            s["etapa"] = "inicial"
            return MSG_INICIAL, None
        if txt == "2":
            _reset(phone)
            return MSG_ATE_LOGO, None
        return "Escolha *1* para fazer outra consulta ou *2* para sair.", None

    # Fallback: etapa desconhecida → recomeça mantendo o modelo escolhido
    _reset(phone, manter_llm=True)
    return _processar_mensagem("", phone)
