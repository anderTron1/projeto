# Assistente Educacional Baseado em RAG e LLMs para Geração de Planos de Estudo Personalizados

> Trabalho de Conclusão de Curso — Artigo Científico  
> Sistema conversacional via WhatsApp para apoio à Orientação Pedagógica no Ensino Médio, com Recuperação Aumentada por Geração (RAG)

---

## Resumo

Este trabalho apresenta o desenvolvimento de um sistema de apoio pedagógico baseado em Modelos de Linguagem de Grande Escala (*Large Language Models* — LLMs) e na técnica de Recuperação Aumentada por Geração (*Retrieval-Augmented Generation* — RAG). O sistema é integrado ao WhatsApp por meio da Z-API e permite que professores consultem o desempenho de alunos, identifiquem estudantes com dificuldades de aprendizagem (nota abaixo de 6,0) e gerem automaticamente planos de estudo personalizados em formato PDF. O conteúdo curricular do bimestre é recuperado da base da escola e enviado ao LLM junto com o pedido; o professor escolhe o modelo entre **OpenAI (GPT)** e **Groq (GPT-OSS 120B)**, e o plano gerado recebe sugestões de vídeo-aulas buscadas na **YouTube Data API v3**.

---

## Índice

1. [Motivação e Contexto Acadêmico](#1-motivação-e-contexto-acadêmico)
2. [Arquitetura do Sistema](#2-arquitetura-do-sistema)
3. [Tecnologias Utilizadas](#3-tecnologias-utilizadas)
4. [Estrutura do Projeto](#4-estrutura-do-projeto)
5. [Instalação e Configuração](#5-instalação-e-configuração)
6. [Variáveis de Ambiente](#6-variáveis-de-ambiente)
7. [Execução](#7-execução)
8. [Fluxo Conversacional no WhatsApp](#8-fluxo-conversacional-no-whatsapp)
9. [Implementação do RAG](#9-implementação-do-rag)
10. [Módulos e Componentes](#10-módulos-e-componentes)
11. [Interface Web de Teste](#11-interface-web-de-teste)
12. [API de Endpoints](#12-api-de-endpoints)
13. [Testes](#13-testes)
14. [Fontes de Dados](#14-fontes-de-dados)
15. [Avaliação com Docentes](#15-avaliação-com-docentes)
16. [Limitações e Trabalhos Futuros](#16-limitações-e-trabalhos-futuros)

---

## 1. Motivação e Contexto Acadêmico

A personalização do processo de ensino-aprendizagem é um desafio amplamente discutido na literatura educacional. Ferramentas que auxiliem o professor a identificar lacunas de aprendizagem e propor intervenções específicas para cada aluno têm potencial de impacto direto nos índices de aprovação e na qualidade do ensino.

Este projeto investiga a aplicação de LLMs integrados à técnica de RAG para a geração automática de planos de estudo personalizados, considerando:

- O histórico de desempenho do aluno (notas por bimestre);
- O conteúdo curricular previsto para a disciplina e o bimestre;
- A capacidade de geração de texto dos modelos de linguagem.

A hipótese central é que fornecer ao LLM o conteúdo curricular real da escola produz planos de estudo mais aderentes ao currículo do que prompts sem contexto.

---

## 2. Arquitetura do Sistema

```
┌─────────────────────────────────────────────────────────────┐
│                     PROFESSOR (WhatsApp)                    │
└───────────────────────────┬─────────────────────────────────┘
                            │ HTTP Webhook (Z-API)
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                     Flask Application (run.py)              │
│  ┌─────────────┐   ┌──────────────┐   ┌──────────────────┐  │
│  │  /webhook   │   │  /api/chat   │   │       /          │  │
│  │ (WhatsApp)  │   │  (Web Test)  │   │  (Web Interface) │  │
│  └──────┬──────┘   └──────┬───────┘   └──────────────────┘  │
└─────────┼─────────────────┼─────────────────────────────────┘
          │                 │
          ▼                 ▼
┌─────────────────────────────────────────────────────────────┐
│              Agente Conversacional (agent.py)               │
│                                                             │
│  ┌─────────────────────────────────────────────────────┐    │
│  │  Máquina de Estados por Sessão (isolada por phone)  │    │
│  │                                                     │    │
│  │  None → escolher_modelo → inicial                   │    │
│  │       → confirmando_disciplina                      │    │
│  │       → confirmando_turma                           │    │
│  │       → confirmando_opcao                           │    │
│  │       → pedir_nome / listando_dificuldades          │    │
│  │       → confirmando_bimestre_plano                  │    │
│  │       → apos_plano                                  │    │
│  └─────────────────────────────────────────────────────┘    │
│                         │                                   │
│            ┌────────────┴────────────┐                      │
│            ▼                         ▼                      │
│  ┌──────────────────┐    ┌───────────────────────────┐      │
│  │  Notas_alunos    │    │      RAG Retriever        │      │
│  │  .csv (pandas)   │    │  aulas_todas_materias.csv │      │
│  │  nome+turma+disc │    │  filtro bimestre+matéria  │      │
│  └──────────────────┘    └────────────┬──────────────┘      │
└───────────────────────────────────────┼─────────────────────┘
                                        │ prompt + contexto
                                        ▼
                          ┌──────────────────────────┐
                          │   LLM (Factory)          │
                          │  ┌────────┐ ┌─────────┐  │
                          │  │ OpenAI │ │  Groq   │  │
                          │  │  GPT   │ │ GPT-OSS │  │
                          │  └────────┘ └─────────┘  │
                          └────────────┬─────────────┘
                                       │ plano gerado
                                       ▼
                          ┌──────────────────────────┐
                          │ YouTube Data API v3      │
                          │ (links de vídeo-aulas)   │
                          └────────────┬─────────────┘
                                       ▼
                          ┌──────────────────────────┐
                          │  Geração de PDF (fpdf2)  │
                          └────────────┬─────────────┘
                                       ▼
                          ┌──────────────────────────┐
                          │  Envio via Z-API         │
                          │  (WhatsApp)              │
                          └──────────────────────────┘
```

---

## 3. Tecnologias Utilizadas

| Categoria | Tecnologia | Versão | Finalidade |
|---|---|---|---|
| Framework Web | Flask | 3.1.2 | Servidor HTTP, Webhook, API REST |
| LLM — OpenAI | GPT (modelo definido em `OPENAI_MODEL`) | SDK `openai` 2.15.0 | Geração de planos de estudo |
| LLM — Groq | GPT-OSS 120B (`openai/gpt-oss-120b`), reserva GPT-OSS 20B | SDK `groq` 1.0.0 | Geração de planos de estudo |
| Vídeo-aulas | YouTube Data API v3 | — | Busca de vídeos para a seção 3 do plano |
| Dados / RAG | Pandas + NumPy | 2.3.3 / 2.2.6 | Consulta às notas e recuperação do conteúdo curricular |
| Geração de PDF | fpdf2 | 2.9.0 | Produção do plano de estudo em PDF |
| Mensageria | Z-API (REST) | — | Integração com o WhatsApp |
| Normalização | Unidecode | 1.4.0 | Remoção de acentos para comparação de textos |
| Configuração | python-dotenv | 1.2.1 | Gerenciamento de variáveis de ambiente |
| Testes | unittest (biblioteca padrão) | — | Testes unitários, de integração e de robustez |

---

## 4. Estrutura do Projeto

```
projeto/
│
├── app/
│   ├── agent/
│   │   ├── agent.py              # Agente conversacional (máquina de estados)
│   │   ├── plano_base.py         # Interface com o módulo RAG
│   │   ├── youtube_search.py     # Busca de vídeo-aulas (YouTube Data API v3)
│   │   ├── rag/
│   │   │   └── retriever.py      # Recuperação do conteúdo curricular
│   │   └── llm/
│   │       ├── base.py           # Classe abstrata LLMBase + classificação de erros
│   │       ├── factory.py        # Fábrica de provedores LLM
│   │       └── models/
│   │           ├── openai_agent.py
│   │           ├── groq_agent.py
│   │           ├── gemini_agent.py   # legado: não é oferecido no menu
│   │           └── system_prompt.py
│   │
│   ├── generate_pdf/
│   │   └── generate_pdf.py       # Geração de PDF com fpdf2
│   │
│   ├── zap/
│   │   └── zapi.py               # Integração com a Z-API (WhatsApp)
│   │
│   └── routes/
│       └── __init__.py
│
├── docs/
│   └── avaliacao/                # Instrumento de avaliação aplicado aos docentes
│
├── tests/
│   ├── test_rag_retriever.py
│   ├── test_agent_utils.py
│   ├── test_agent_flow.py
│   ├── test_pdf_generator.py
│   ├── test_plano_base.py
│   ├── test_youtube_search.py
│   ├── test_robustez.py
│   └── integration/
│       ├── test_agent_rag_pipeline.py
│       ├── test_api_flask.py
│       └── test_full_pipeline.py
│
├── templates/
│   └── chat.html                 # Interface web de teste
│
├── static/pdfs/                  # PDFs gerados (não versionado; apagados após 15 min)
│
├── bases/
│   ├── conteudo/
│   │   ├── matematica/           # Planejamentos de Matemática (PDF)
│   │   └── portugues/            # Planejamentos de Português (PDF)
│   └── notas/                    # Mapas de notas (NÃO versionado — dados de alunos)
│
├── pre-processamento.ipynb       # Extração do conteúdo curricular dos PDFs → CSV
├── pre-processamento_notas.ipynb # Extração dos mapas de notas → Notas_alunos.csv
├── aulas_todas_materias.csv      # Base curricular usada pelo RAG (295 registros)
├── Notas_alunos.csv              # Notas dos alunos (NÃO versionado — dados de alunos)
├── run.py                        # Ponto de entrada da aplicação Flask
├── .env                          # Variáveis de ambiente (não versionado)
└── requirements.txt
```

---

## 5. Instalação e Configuração

### Pré-requisitos

- Python 3.10+
- Chave de API de ao menos um dos provedores: OpenAI ou Groq
- Chave da YouTube Data API v3 (opcional: sem ela o plano é gerado sem links de vídeo)
- Conta Z-API para integração com o WhatsApp (opcional para testes via interface web)
- ngrok ou similar para expor o servidor localmente (necessário para o webhook do WhatsApp)
- Um arquivo `Notas_alunos.csv` no formato descrito na [seção 14](#14-fontes-de-dados) (os dados reais não são distribuídos)

### Instalação

```bash
# 1. Clone o repositório
git clone https://github.com/anderTron1/projeto.git
cd projeto

# 2. Crie e ative o ambiente virtual
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/Mac

# 3. Instale as dependências
pip install -r requirements.txt
```

---

## 6. Variáveis de Ambiente

Crie um arquivo `.env` na raiz do projeto com as seguintes variáveis:

```env
# ── Provedores de LLM ──────────────────────────────────────────
LLM_PROVIDER=groq                 # Provider padrão: groq | openai

OPENAI_API_KEY=sua_chave_openai
OPENAI_MODEL=nome_do_modelo_gpt   # padrão no código: gpt-4o-mini

GROQ_API_KEY=sua_chave_groq
GROQ_MODEL=openai/gpt-oss-120b    # se indisponível, cai para openai/gpt-oss-20b

# ── Vídeo-aulas ────────────────────────────────────────────────
YOUTUBE_API_KEY=sua_chave_youtube

# ── Dados ──────────────────────────────────────────────────────
NOTAS_ALUNOS=Notas_alunos.csv
PLANOS_CSV=aulas_todas_materias.csv

# ── Servidor / WhatsApp ────────────────────────────────────────
BASE_URL=https://seu-subdominio.ngrok-free.app   # URL pública para servir os PDFs

ZAPI_INSTANCE=sua_instancia
ZAPI_TOKEN=seu_token
ZAPI_CLIENT_TOKEN=seu_client_token
```

> **Nota:** o arquivo `.env` já está no `.gitignore` e não deve ser versionado.

---

## 7. Execução

### Servidor de desenvolvimento

```bash
python run.py
```

O servidor inicia na porta **8080**. Acesse:

- **Interface web de teste:** `http://localhost:8080`
- **Webhook WhatsApp:** `http://localhost:8080/webhook` (configurar na Z-API)

### Expondo localmente com ngrok (para WhatsApp)

```bash
ngrok http 8080
```

Copie a URL gerada (ex.: `https://4921-xxx.ngrok-free.app`) e:
1. Configure-a como `BASE_URL` no `.env`;
2. Registre `<BASE_URL>/webhook` como webhook na Z-API.

---

## 8. Fluxo Conversacional no WhatsApp

O agente é implementado como uma **máquina de estados determinística por sessão**, isolada por número de telefone. Cada professor tem sua própria sessão, e mensagens do mesmo número são processadas uma de cada vez (um *lock* por usuário).

```
┌──────────────────────────────────────────────────────┐
│  INÍCIO                                              │
│  "Qual modelo de IA deseja usar?"                    │
│  1 - OpenAI (GPT)   2 - Groq (GPT-OSS)               │
└────────────────────┬─────────────────────────────────┘
                     │
                     ▼
┌──────────────────────────────────────────────────────┐
│  "Deseja consultar alunos?"  1 - Sim  2 - Não        │
└────────────────────┬─────────────────────────────────┘
                     │ 1
                     ▼
┌──────────────────────────────────────────────────────┐
│  "Qual disciplina?"                                  │
│  1 - ARTE  2 - BIOLOGIA  3 - EDUCAÇÃO FÍSICA  ...    │
└────────────────────┬─────────────────────────────────┘
                     │
                     ▼
┌──────────────────────────────────────────────────────┐
│  "Qual turma?"   1 - 1A  ...                         │
└────────────────────┬─────────────────────────────────┘
                     │
                     ▼
┌──────────────────────────────────────────────────────┐
│  "O que deseja fazer?"                               │
│  1 - Gerar plano para aluno específico               │
│  2 - Listar alunos com dificuldade (nota < 6.0)      │
└───────────┬──────────────────────────┬───────────────┘
            │ 1                        │ 2
            ▼                          ▼
┌───────────────────┐    ┌─────────────────────────────┐
│ "Nome do aluno?"  │    │ Lista de alunos com nota < 6│
│ Busca por partes  │    │ Ex: João — 1º Bim: 4.5      │
│ do nome, sem      │    │     Maria — 2º Bim: 3.8     │
│ acentos, na turma │    └──────────────┬──────────────┘
│ e disciplina      │                   │ seleciona aluno
└─────────┬─────────┘                   │
          │ aluno encontrado            │
          ▼                             ▼
┌──────────────────────────────────────────────────────┐
│  Bimestres com nota < 6.0                            │
│  (auto-selecionado se houver apenas 1 bimestre)      │
└────────────────────┬─────────────────────────────────┘
                     │ seleciona bimestre
                     ▼
┌──────────────────────────────────────────────────────┐
│  RAG recupera o conteúdo curricular do bimestre      │
│  LLM gera o plano (4 seções)                         │
│  Seção 3 recebe links reais do YouTube               │
│  PDF gerado e enviado via WhatsApp                   │
└────────────────────┬─────────────────────────────────┘
                     │
                     ▼
┌──────────────────────────────────────────────────────┐
│  "Deseja fazer outra consulta?"                      │
└──────────────────────────────────────────────────────┘
```

### Comandos aceitos em qualquer etapa

| Comando | Efeito |
|---|---|
| `menu`, `inicio`, `voltar`, `reiniciar`, `recomecar` | Volta ao início, mantendo o modelo escolhido |
| `sair`, `cancelar`, `encerrar`, `tchau` | Encerra a sessão |
| `modelo`, `trocar modelo`, `trocar ia`, `mudar modelo` | Troca o provedor de LLM |
| `pdf` | Reenvia o último PDF gerado (disponível por 15 minutos) |

Mensagens que não são texto (áudio, imagem, figurinha) recebem um aviso de que o bot só entende texto.

---

## 9. Implementação do RAG

### Conceito

A técnica de *Retrieval-Augmented Generation* (RAG) combina dois componentes:

1. **Recuperação (*Retrieval*):** busca de trechos relevantes em uma base de conhecimento externa;
2. **Geração (*Generation*):** uso do LLM para produzir texto com base nos trechos recuperados.

Neste projeto, a base de conhecimento é o arquivo `aulas_todas_materias.csv`, que contém o conteúdo curricular das aulas de Matemática e Português organizadas por bimestre, extraído dos planejamentos em PDF (`pre-processamento.ipynb`).

### Implementação (`app/agent/rag/retriever.py`)

A recuperação é **determinística e baseada em filtros**, sem embeddings nem índice vetorial:

1. **Carregamento:** o CSV é carregado uma única vez em memória (*cache*), com o texto normalizado (sem acentos, minúsculas) e tokenizado;
2. **Filtragem:** são selecionados os registros do **bimestre** e da **matéria** do aluno;
3. **Agregação:** até **15 registros** (`top_k = 15`) são concatenados;
4. **Limite de tamanho:** o conteúdo é cortado em 6.000 caracteres antes de entrar no prompt, para respeitar o limite de tokens por minuto do plano gratuito da Groq.

O módulo também tem uma função de pontuação por sobreposição de palavras (`_score`), mas a consulta usada hoje é apenas o nome do aluno, então na prática o resultado é definido pelo filtro de bimestre e matéria.

**Privacidade:** o nome do aluno **não é enviado** ao provedor de LLM; o prompt leva apenas disciplina, bimestre, nota e conteúdo curricular. O nome aparece somente no PDF, gerado localmente.

A escolha por uma recuperação simples foi motivada pelo tamanho reduzido do corpus (295 registros) e pela sua alta estruturação (cada registro já está associado a um bimestre e a uma matéria).

---

## 10. Módulos e Componentes

### `app/agent/agent.py` — Agente Conversacional

| Função | Descrição |
|---|---|
| `chat_agent_response(msg, phone)` | Ponto de entrada; roteia a mensagem para o estado atual da sessão |
| `_session(phone)` | Retorna ou cria a sessão isolada para o número de telefone |
| `_reset(phone, manter_llm)` | Limpa a sessão; preserva o LLM se solicitado |
| `_comando_global(txt, phone, session)` | Trata os comandos `menu`, `sair` e `modelo` |
| `_buscar_aluno(nome, disc, turma)` | Busca alunos por partes do nome, com normalização |
| `_bims_abaixo(row)` | Retorna os bimestres com nota < 6.0 |
| `_listar_com_dificuldade(disc, turma)` | Lista os alunos com pelo menos uma nota < 6.0 |
| `_gerar_plano(session)` | Monta o prompt com o conteúdo do RAG e chama o LLM |
| `_inserir_links_youtube(plano, disc, bim)` | Substitui a seção 3 do plano por vídeos reais do YouTube |

### `app/agent/rag/retriever.py` — Recuperador

| Função | Descrição |
|---|---|
| `recuperar_conteudo(bimestre, materia, query_extra, top_k)` | Retorna o conteúdo curricular do bimestre e matéria |
| `_carregar()` | Carrega e indexa o CSV em memória (cache) |
| `_score(tokens_doc, query_tokens)` | Pontuação por sobreposição de palavras |

### `app/agent/llm/` — Provedores LLM

Implementa o padrão *Factory* + *Strategy*:

- `LLMBase` (classe abstrata): define `gerar_texto()` e `gerar_texto_com_historico()` e classifica os erros das APIs (limite de uso, chave inválida, modelo indisponível, rede);
- `OpenAIAgent` e `GroqAgent`: implementações concretas oferecidas no menu;
- `GroqAgent` tenta `openai/gpt-oss-120b` e, se o modelo estiver indisponível, usa `openai/gpt-oss-20b`;
- `get_llm_agent(provider)`: fábrica que instancia o provedor correto.

Quando a API falha, o professor recebe uma mensagem explicando o problema e a opção de tentar de novo ou trocar de modelo.

### `app/agent/youtube_search.py` — Vídeo-aulas

Busca vídeos na YouTube Data API v3 a partir dos tópicos que o LLM sugeriu na seção 3 do plano. Sem `YOUTUBE_API_KEY`, o plano é gerado normalmente, sem links.

### `app/generate_pdf/generate_pdf.py` — Geração de PDF

Converte o plano gerado pelo LLM em PDF utilizando fpdf2, com suporte a:
- Formatação Markdown básica (`**negrito**`, `*itálico*`);
- Cabeçalho com título e data;
- Rodapé com numeração de páginas.

O PDF fica em `static/pdfs/` por 15 minutos (para o comando `pdf`) e depois é apagado.

---

## 11. Interface Web de Teste

Uma interface de chat é disponibilizada em `http://localhost:8080` para testar o agente sem necessidade do WhatsApp.

**Características:**
- Layout inspirado no WhatsApp;
- Sessão isolada por aba do navegador (UUID aleatório);
- Botão para baixar o PDF gerado diretamente no chat;
- Botão "Nova sessão" para reiniciar a conversa;
- Coexistência com o webhook do WhatsApp (sessões independentes).

---

## 12. API de Endpoints

### Interface Web

| Método | Rota | Descrição |
|---|---|---|
| `GET` | `/` | Serve a interface HTML de teste |
| `POST` | `/api/chat` | Processa uma mensagem e retorna a resposta do agente |
| `POST` | `/api/chat/reset` | Limpa a sessão de um `session_id` |

**Payload `/api/chat`:**
```json
{
  "message": "1",
  "session_id": "web_abc123"
}
```

**Resposta:**
```json
{
  "response": "Qual disciplina?\n\n1 - ARTE\n2 - BIOLOGIA\n...",
  "pdf_url": null
}
```

### WhatsApp (Z-API)

| Método | Rota | Descrição |
|---|---|---|
| `POST` | `/webhook` | Recebe mensagens do WhatsApp via Z-API |

**Payload esperado da Z-API:**
```json
{
  "isGroup": false,
  "phone": "5511999999999",
  "text": {
    "message": "1"
  }
}
```

Mensagens de grupo, mensagens enviadas pelo próprio bot (`fromMe`) e eventos que não são `ReceivedCallback` são ignorados. O processamento é feito em segundo plano e o webhook responde imediatamente.

---

## 13. Testes

O projeto conta com **182 testes**, executados com o `unittest` da biblioteca padrão. O LLM, a Z-API e o YouTube são mockados, então os testes **não consomem cota das APIs**.

```bash
python -m unittest discover -s tests -t .
```

| Arquivo | Componente |
|---|---|
| `test_rag_retriever.py` | Normalização, tokenização, pontuação e recuperação |
| `test_agent_utils.py` | Sessões, menus, busca de alunos, notas e formatação |
| `test_agent_flow.py` | Fluxo conversacional completo (LLM e PDF mockados) |
| `test_pdf_generator.py` | Normalização de texto e geração de PDF |
| `test_plano_base.py` | Interface com o módulo RAG |
| `test_youtube_search.py` | Busca de vídeos e inserção dos links no plano |
| `test_robustez.py` | Comandos globais, falhas das APIs (fallback, limite de uso, chave inválida), webhook e envio do PDF |
| `integration/test_agent_rag_pipeline.py` | Agente ↔ RAG: o prompt contém conteúdo curricular real |
| `integration/test_api_flask.py` | Flask ↔ Agente: rotas HTTP e webhook |
| `integration/test_full_pipeline.py` | Pipeline completo: navegação → RAG → PDF em disco |

> Os testes leem o `Notas_alunos.csv`, que não é distribuído; para executá-los é preciso ter um arquivo nesse formato na raiz do projeto.

---

## 14. Fontes de Dados

> **Privacidade:** as notas dos alunos são dados reais de uma escola e **não são distribuídas** neste repositório (`Notas_alunos.csv` e `bases/notas/` estão no `.gitignore`). Abaixo está apenas o formato esperado.

### `Notas_alunos.csv` (não versionado)

| Campo | Tipo | Descrição |
|---|---|---|
| `turma` | string | Identificador da turma (ex.: `1A`) |
| `ano_letivo` | int | Ano letivo (ex.: `2024`) |
| `matricula` | string | Matrícula do aluno |
| `aluno` | string | Nome completo do aluno |
| `disciplina` | string | Nome da disciplina |
| `nota_1bim` | float | Nota do 1º bimestre |
| `nota_2bim` | float | Nota do 2º bimestre |
| `nota_3bim` | float | Nota do 3º bimestre |
| `nota_4bim` | float | Nota do 4º bimestre |
| `para_fechar` | float | Nota necessária para fechar o ano |
| `status` | string | Situação (Aprovado, Transferido etc.) |

**Encoding:** UTF-8. A base usada no trabalho tem 336 registros (1 turma, 12 disciplinas).

### `aulas_todas_materias.csv`

Base de conhecimento curricular utilizada pelo módulo RAG.

| Campo | Tipo | Descrição |
|---|---|---|
| `ano` | int | Ano letivo da aula |
| `bimestre` | int | Bimestre (1 a 4) |
| `materia` | string | Disciplina (`matematica`, `portugues`) |
| `data` | string | Data da aula |
| `texto` | string | Conteúdo curricular da aula |

**Dimensões:** 295 registros × 5 colunas · Encoding: latin-1

---

## 15. Avaliação com Docentes

O sistema foi avaliado por docentes com o *System Usability Scale* (SUS), o *Technology Acceptance Model* (TAM), a *Single Ease Question* (SEQ) e uma rubrica de qualidade dos planos gerados por cada modelo, aplicada às cegas. O instrumento aplicado está em [`docs/avaliacao/`](docs/avaliacao/).

---

## 16. Limitações e Trabalhos Futuros

### Limitações atuais

- **Cobertura curricular:** o RAG cobre apenas Matemática e Português; nas demais disciplinas o plano é gerado sem conteúdo curricular;
- **Recuperação simples:** a seleção por bimestre e matéria funciona para o corpus atual, mas não ranqueia os trechos por relevância para a dificuldade do aluno;
- **Persistência de sessão:** o estado conversacional fica em memória; reiniciar o servidor encerra todas as sessões ativas;
- **Concorrência:** as sessões usam um *lock* por usuário em memória; em produção, recomenda-se armazenamento externo (por exemplo, Redis).

### Trabalhos futuros

1. **Recuperação semântica:** uso de embeddings para ranquear o conteúdo de acordo com a dificuldade do aluno;
2. **Expansão curricular:** inclusão de conteúdo para todas as disciplinas presentes nas notas;
3. **Persistência em banco de dados:** armazenamento de sessões e do histórico de planos gerados;
4. **Exercícios:** geração de listas de exercícios junto com o plano (sugestão dos docentes na avaliação);
5. **Dashboard web:** painel com o desempenho agregado da turma e o histórico de planos por professor.

---

## Licença

Este projeto foi desenvolvido para fins acadêmicos no contexto de Trabalho de Conclusão de Curso. Os dados de alunos utilizados no desenvolvimento são reais e, por isso, não estão incluídos no repositório.
