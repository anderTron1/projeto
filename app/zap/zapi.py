import base64
import os
import requests

from dotenv import load_dotenv

load_dotenv()
ZAPI_TOKEN = os.getenv("ZAPI_TOKEN")
ZAPI_INSTANCE = os.getenv("ZAPI_INSTANCE")
ZAPI_CLIENT_TOKEN = os.getenv("ZAPI_CLIENT_TOKEN")

TIMEOUT = 60


def _base_url() -> str:
    return f"https://api.z-api.io/instances/{ZAPI_INSTANCE}/token/{ZAPI_TOKEN}"


def _headers() -> dict:
    headers = {"Content-Type": "application/json"}
    if ZAPI_CLIENT_TOKEN:
        headers["client-token"] = ZAPI_CLIENT_TOKEN
    return headers


def _post(endpoint: str, payload: dict, descricao: str) -> bool:
    """Faz o POST na Z-API e devolve True somente se a mensagem foi aceita."""
    try:
        resp = requests.post(f"{_base_url()}/{endpoint}", json=payload,
                             headers=_headers(), timeout=TIMEOUT)
    except Exception as e:
        print(f"[Z-API] Falha de conexão ao enviar {descricao}: {e}")
        return False

    resumo = resp.text[:300]
    if resp.status_code >= 400:
        print(f"[Z-API] Erro ao enviar {descricao} ({resp.status_code}): {resumo}")
        return False
    try:
        corpo = resp.json()
    except ValueError:
        corpo = {}
    if isinstance(corpo, dict) and corpo.get("error"):
        print(f"[Z-API] Erro ao enviar {descricao}: {resumo}")
        return False

    print(f"[Z-API] {descricao} enviado ({resp.status_code}): {resumo}")
    return True


def enviar_whatsapp(numero, mensagem=None, url_pdf=None) -> bool:
    ok = True
    if mensagem:
        ok = _post("send-text", {"phone": numero, "message": mensagem}, "texto") and ok
    if url_pdf:
        ok = send_pdf_via_url(url_pdf, numero, caption="") and ok
    return ok


def send_pdf_via_url(file_url, phone, caption) -> bool:
    """Envia PDF informando uma URL pública (a Z-API precisa conseguir baixá-la)."""
    payload = {
        "phone": phone,
        "document": file_url,
        "fileName": "Plano_de_Aula.pdf",
        "caption": caption,
    }
    return _post("send-document/pdf", payload, "PDF (URL)")


def send_pdf_base64(caminho_pdf, phone, caption) -> bool:
    """
    Envia o PDF com o conteúdo embutido em base64.

    Não depende de a Z-API conseguir baixar o arquivo pelo ngrok
    (URL antiga, página de aviso do ngrok, arquivo já removido etc.).
    """
    try:
        with open(caminho_pdf, "rb") as f:
            conteudo = base64.b64encode(f.read()).decode("ascii")
    except OSError as e:
        print(f"[Z-API] Não foi possível ler o PDF {caminho_pdf}: {e}")
        return False

    payload = {
        "phone": phone,
        "document": f"data:application/pdf;base64,{conteudo}",
        "fileName": "Plano_de_Aula.pdf",
        "caption": caption,
    }
    return _post("send-document/pdf", payload, "PDF (base64)")
