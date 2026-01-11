import pandas as pd
import unidecode
import os
from dotenv import load_dotenv

load_dotenv()

PLANOS_CSV = os.getenv("PLANOS_CSV")

def normalizar(texto):
    return unidecode.unidecode(str(texto)).strip().lower()

def obter_plano_base(bimestre, materia):
    df = pd.read_csv(PLANOS_CSV)
    print(df)

    df["materia_norm"] = df["materia"].apply(normalizar)
    materia_norm = normalizar(materia)

    filtro = df[
        (df["bimestre"] == int(bimestre)) &
        (df["materia_norm"] == materia_norm)
    ]

    if filtro.empty:
        return None

    return filtro.iloc[0]["texto"]
