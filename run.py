from flask import Flask, request, jsonify, render_template
from app.agent.agent import chat_agent_response, SESSIONS, MSG_ERRO_INTERNO
from app.zap.zapi import enviar_whatsapp, send_pdf_base64, send_pdf_via_url
import os
import threading
import time
import traceback
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()
app = Flask(__name__)
BASE_URL = (os.getenv("BASE_URL") or "").rstrip("/")
PASTA_PDFS = Path(__file__).resolve().parent / "static" / "pdfs"

# Se True, NÃO envia as mensagens de texto pelo WhatsApp (só o PDF). Útil para depuração.
SILENCIAR_TEXTO = False

# Tempo que o PDF fica disponível para reenvio (comando "pdf") antes de ser apagado
TEMPO_REMOCAO_PDF = 15 * 60

# Último PDF gerado por número, para o comando "pdf" (reenviar)
ULTIMO_PDF: dict[str, str] = {}

CAPTION_PDF = "Aqui está o seu plano de aula em PDF."
MSG_FALHA_PDF = (
    "O plano foi gerado, mas não consegui enviar o arquivo PDF agora.\n\n"
    "Envie *pdf* para eu tentar enviar de novo, ou *menu* para começar outra consulta."
)
MSG_SEM_PDF = "Não encontrei um PDF recente para reenviar. Envie *menu* para gerar um novo plano."


@app.after_request
def add_header(response):
    response.headers['ngrok-skip-browser-warning'] = 'true'
    return response


def _enviar_pdf(numero: str, nome_pdf: str) -> bool:
    """Tenta enviar em base64 (não depende do ngrok); se falhar, tenta pela URL pública."""
    caminho_local = PASTA_PDFS / nome_pdf
    if send_pdf_base64(caminho_local, phone=numero, caption=CAPTION_PDF):
        return True
    if BASE_URL:
        url_publica = f"{BASE_URL}/static/pdfs/{nome_pdf}"
        print(f"Tentando enviar o PDF pela URL: {url_publica}")
        return send_pdf_via_url(url_publica, phone=numero, caption=CAPTION_PDF)
    return False


def processar_e_enviar(numero, mensagem_texto):
    # Comando para reenviar o último PDF (quando o envio anterior falhou)
    if mensagem_texto.strip().lower() == "pdf" and numero in ULTIMO_PDF:
        nome_pdf = ULTIMO_PDF[numero]
        if (PASTA_PDFS / nome_pdf).exists() and _enviar_pdf(numero, nome_pdf):
            return
        enviar_whatsapp(numero, mensagem=MSG_SEM_PDF if not (PASTA_PDFS / nome_pdf).exists()
                        else MSG_FALHA_PDF)
        return

    try:
        resposta, pdf_path = chat_agent_response(mensagem_texto, phone=numero)
    except Exception:
        print(f"Erro ao processar mensagem de {numero}:\n{traceback.format_exc()}")
        enviar_whatsapp(numero, mensagem=MSG_ERRO_INTERNO)
        return

    print(f"Resposta IA: {resposta} | PDF Gerado: {pdf_path}")

    if not SILENCIAR_TEXTO:
        enviar_whatsapp(numero, mensagem=resposta)

    if pdf_path:
        time.sleep(1)
        ULTIMO_PDF[numero] = pdf_path
        if not _enviar_pdf(numero, pdf_path):
            enviar_whatsapp(numero, mensagem=MSG_FALHA_PDF)
        threading.Thread(target=remove_pdf_file, args=(pdf_path, numero), daemon=True).start()


@app.route("/webhook", methods=["POST"])
def webhook():
    data = request.get_json(silent=True) or {}

    if data.get("isGroup", True):
        return jsonify({"status": "ok", "response": "Ignorado"})

    # Ignora mensagens enviadas pelo próprio bot (senão ele responde a si mesmo)
    # e eventos que não são mensagens recebidas (status, presença etc.)
    if data.get("fromMe") or data.get("type", "ReceivedCallback") != "ReceivedCallback":
        return jsonify({"status": "ok", "response": "Ignorado"})

    numero = data.get("phone") or data.get("number")
    mensagem = (data.get("text") or {}).get("message")

    if numero and not mensagem:
        # Áudio, imagem, figurinha... o bot só entende texto: avisa o usuário
        threading.Thread(
            target=enviar_whatsapp,
            args=(numero, "Por enquanto só entendo mensagens de *texto*. "
                          "Responda com o número da opção ou envie *menu* para recomeçar."),
            daemon=True,
        ).start()

    if not mensagem or not numero:
        return jsonify({"status": "erro", "response": "Dados incompletos"})

    thread = threading.Thread(target=processar_e_enviar, args=(numero, mensagem), daemon=True)
    thread.start()

    return jsonify({"status": "processando"}), 200


def remove_pdf_file(nome_arquivo, numero=None, time_remove_file=TEMPO_REMOCAO_PDF):
    """Remove o PDF da pasta static/pdfs após um tempo (dá margem para reenvio)."""
    nome_arquivo = os.path.basename(nome_arquivo)
    caminho_local = PASTA_PDFS / nome_arquivo

    time.sleep(time_remove_file)

    if numero and ULTIMO_PDF.get(numero) == nome_arquivo:
        ULTIMO_PDF.pop(numero, None)
    try:
        if caminho_local.exists():
            caminho_local.unlink()
            print(f"Arquivo {nome_arquivo} removido com sucesso.")
    except Exception as e:
        print(f"Erro ao remover arquivo: {e}")

# ── Interface web de teste ─────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("chat.html")

@app.route("/api/chat", methods=["POST"])
def api_chat():
    try:
        data = request.get_json(silent=True) or {}
        mensagem   = data.get("message", "")
        session_id = data.get("session_id", "web_default")

        resposta, pdf_path = chat_agent_response(mensagem, phone=session_id)

        pdf_url = f"/static/pdfs/{pdf_path}" if pdf_path else None
        return jsonify({"response": resposta, "pdf_url": pdf_url})
    except Exception:
        print(f"Erro em /api/chat:\n{traceback.format_exc()}")
        return jsonify({"response": MSG_ERRO_INTERNO, "pdf_url": None}), 500

@app.route("/api/chat/reset", methods=["POST"])
def api_chat_reset():
    data = request.get_json(silent=True) or {}
    session_id = data.get("session_id", "web_default")
    SESSIONS.pop(session_id, None)
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(host='0.0.0.0', port=8080, debug=True)
