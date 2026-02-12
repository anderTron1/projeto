from flask import Flask, request, jsonify
from app.agent.agent import chat_agent_response
from app.zap.zapi import enviar_whatsapp, send_pdf_via_url
import os
import threading
import time
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()
app = Flask(__name__)
BASE_URL = os.getenv("BASE_URL")

# Variável de controle: 
# Se True, envia as mensagens de texto. 
# Se False, bloqueia os textos mas mantém o envio do PDF.
teste = False 

@app.after_request
def add_header(response):
    response.headers['ngrok-skip-browser-warning'] = 'true'
    return response

def processar_e_enviar(numero, mensagem_texto):
    global teste # Acessa a variável global definida acima
    try:
        # 1. Obtém resposta e caminho do PDF do Agente
        resposta, pdf_path = chat_agent_response(mensagem_texto)
        print(f"Resposta IA: {resposta} | PDF Gerado: {pdf_path}")

        # 2. Envia a resposta de TEXTO (Depende da variável teste)
        if not teste:
            print(f"Enviando resposta de texto para {numero}...")
            enviar_whatsapp(numero, mensagem=resposta)
        else:
            print("Envio de texto ignorado (Modo teste=False).")

        # 3. Envia o PDF (Independente da variável teste, conforme solicitado)
        if pdf_path:
            time.sleep(2) 
            url_publica_pdf = f"{BASE_URL}/static/pdfs/{pdf_path}"
            print(f"Enviando PDF via Z-API: {url_publica_pdf}")
            
            send_pdf_via_url(
                file_url=url_publica_pdf, 
                phone=numero, 
                caption="Aqui está o seu plano de aula em PDF."
            )

            threading.Thread(target=remove_pdf_file, args=(url_publica_pdf,)).start()
            
    except Exception as e:
        print(f"Erro no processamento em background: {e}")

@app.route("/webhook", methods=["POST"])
def webhook():
    data = request.json

    if data.get("isGroup", True):
        return jsonify({"status": "ok", "response": "Ignorado"})

    numero = data.get("phone") or data.get("number")
    mensagem = data.get("text", {}).get("message")
    
    if not mensagem or not numero:
        return jsonify({"status": "erro", "response": "Dados incompletos"})

    thread = threading.Thread(target=processar_e_enviar, args=(numero, mensagem))
    thread.start()

    return jsonify({"status": "processando"}), 200


def remove_pdf_file(caminho_ou_url, time_remove_file=10):
    """Extrai o nome do arquivo e remove da pasta static/pdfs após delay seguro."""
    nome_arquivo = os.path.basename(caminho_ou_url)

    base_path = Path(__file__).resolve().parent 
    caminho_local = base_path / "static" / "pdfs" / nome_arquivo
    
    print(f"Agendando remoção de {nome_arquivo} em {time_remove_file} segundos...")
    time.sleep(time_remove_file) 
    
    try:
        if caminho_local.exists():
            caminho_local.unlink()
            print(f"Arquivo {nome_arquivo} removido com sucesso.")
        else:
            print(f"Arquivo não encontrado para remoção: {caminho_local}")
    except Exception as e:
        print(f"Erro ao remover arquivo: {e}")

if __name__ == "__main__":
    app.run(port=5050, debug=True, use_reloader=False)