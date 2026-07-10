from app.agent.rag.retriever import recuperar_conteudo


def obter_plano_base(bimestre: int, materia: str, query_extra: str = "") -> str | None:
    """Recupera o conteúdo curricular via RAG para o bimestre e matéria dados."""
    return recuperar_conteudo(bimestre, materia, query_extra)
