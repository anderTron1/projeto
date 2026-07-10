"""
RAG (Retrieval-Augmented Generation) — recuperação de conteúdo curricular.

Carrega o CSV de planos de aula uma única vez e ranqueia os trechos mais
relevantes para o bimestre/matéria pedido usando pontuação por sobreposição
de palavras-chave (TF-like), sem dependências externas além de numpy/pandas.
"""
import os
import numpy as np
import pandas as pd
import unidecode
from dotenv import load_dotenv

load_dotenv()

_df: pd.DataFrame | None = None
PLANOS_CSV = os.getenv("PLANOS_CSV", "aulas_todas_materias.csv")


def _normalizar(texto: str) -> str:
    return unidecode.unidecode(str(texto)).strip().lower()


def _tokenizar(texto: str) -> set[str]:
    return set(_normalizar(texto).split())


def _carregar() -> pd.DataFrame:
    global _df
    if _df is None:
        df = pd.read_csv(PLANOS_CSV, encoding="latin-1")
        df["materia_norm"] = df["materia"].apply(_normalizar)
        df["tokens"] = df["texto"].apply(_tokenizar)
        _df = df
    return _df


def _score(tokens_doc: set, query_tokens: set) -> float:
    if not query_tokens:
        return 0.0
    return len(tokens_doc & query_tokens) / len(query_tokens)


def recuperar_conteudo(
    bimestre: int,
    materia: str,
    query_extra: str = "",
    top_k: int = 15,
) -> str | None:
    """
    Retorna os trechos curriculares mais relevantes para o bimestre/matéria.
    Se query_extra for fornecido, os trechos são ranqueados por relevância.
    Retorna None se não houver conteúdo para a matéria.
    """
    df = _carregar()
    materia_norm = _normalizar(materia)

    filtro = df[
        (df["bimestre"] == int(bimestre)) &
        (df["materia_norm"] == materia_norm)
    ]

    if filtro.empty:
        # Tenta match parcial (ex: "matematica" encontra "matematica avancada")
        filtro = df[
            (df["bimestre"] == int(bimestre)) &
            (df["materia_norm"].str.contains(materia_norm, na=False))
        ]

    if filtro.empty:
        return None

    filtro = filtro.copy()

    if query_extra.strip():
        query_tokens = _tokenizar(query_extra)
        scores = np.array([_score(t, query_tokens) for t in filtro["tokens"]])
        ordem = np.argsort(scores)[::-1]
        filtro = filtro.iloc[ordem]

    textos = filtro["texto"].dropna().head(top_k).tolist()
    return "\n\n---\n\n".join(textos)
