import os
import requests
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
ZAPI_TOKEN = os.getenv("ZAPI_TOKEN")
ZAPI_INSTANCE = os.getenv("ZAPI_INSTANCE")
ZAPI_CLIENT_TOKEN = os.getenv("ZAPI_CLIENT_TOKEN")

def remove_pdf_file(nome_arquivo):
    # Obtém o caminho absoluto da pasta static/pdfs
    base_path = Path(__file__).parent.parent.parent # Ajuste dependendo de onde está o zapi.py
    caminho_local = base_path / "static" / "pdfs" / nome_arquivo
    
    try:
        if caminho_local.exists():
            caminho_local.unlink()
            print(f"Arquivo {nome_arquivo} removido com sucesso.")
    except Exception as e:
        print(f"Erro ao remover arquivo: {e}")

def enviar_whatsapp(numero, mensagem=None, url_pdf=None):
    

    headers = {"Content-Type": "application/json"}
    if ZAPI_CLIENT_TOKEN:
        headers["client-token"] = ZAPI_CLIENT_TOKEN

    # --- Envio de Texto ---
    if mensagem:
        requests.post(
            f"https://api.z-api.io/instances/{ZAPI_INSTANCE}/token/{ZAPI_TOKEN}/send-text",
            json={"phone": numero, "message": mensagem},
            headers=headers
        )

    # --- Envio de PDF via URL ---
    if url_pdf:
        payload = {
            "phone": numero,
            "document": url_pdf,
            "fileName": "Plano_de_Aula.pdf"
        }
        url_endpoint = f"https://api.z-api.io/instances/{ZAPI_INSTANCE}/token/{ZAPI_TOKEN}/send-document"
        
        resp = requests.post(url_endpoint, json=payload, headers=headers)
        print(f"Z-API PDF via URL ({resp.status_code}): {resp.text}")

def send_pdf_via_url(file_url, phone, caption):
    """Envia PDF via URL"""
    # Endpoint correto para PDF via URL
    url_endpoint = f"https://api.z-api.io/instances/{ZAPI_INSTANCE}/token/{ZAPI_TOKEN}/send-document/pdf"
    
    headers = {"Content-Type": "application/json"}
    if ZAPI_CLIENT_TOKEN:
        headers["client-token"] = ZAPI_CLIENT_TOKEN

    payload = {
        "phone": phone,
        "document": file_url,
        "fileName": "Plano_de_Aula.pdf",
        "caption": caption
    }

    try:
        response = requests.post(url_endpoint, headers=headers, json=payload)
        remove_pdf_file(file_url)
        print(f"Z-API Resposta PDF ({response.status_code}): {response.text}")
    except Exception as e:
        print(f"Erro ao conectar com Z-API: {e}")