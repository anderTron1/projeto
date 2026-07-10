# Assistente Educacional Baseado em RAG e LLMs para Geração de Planos de Estudo Personalizados

> Trabalho de Conclusão de Curso — Artigo Científico  
> Sistema conversacional via WhatsApp para apoio pedagógico com Recuperação Aumentada por Geração (RAG)

---

## Resumo

Este trabalho apresenta o desenvolvimento de um sistema de apoio pedagógico baseado em Modelos de Linguagem de Grande Escala (*Large Language Models* — LLMs) e na técnica de Recuperação Aumentada por Geração (*Retrieval-Augmented Generation* — RAG). O sistema é integrado ao WhatsApp por meio da API Z-API e permite que professores consultem o desempenho de alunos, identifiquem estudantes com dificuldades de aprendizagem e gerem automaticamente planos de estudo personalizados em formato PDF. A arquitetura combina recuperação de conteúdo curricular via RAG, processamento de linguagem natural com spaCy e geração de texto com modelos como LLaMA 3 (Groq), GPT-4o-mini (OpenAI) e Gemini (Google).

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
15. [Limitações e Trabalhos Futuros](#15-limitações-e-trabalhos-futuros)

---

## 1. Motivação e Contexto Acadêmico

A personalização do processo de ensino-aprendizagem é um desafio amplamente discutido na literatura educacional. Ferramentas que auxiliem o professor a identificar lacunas de aprendizagem e propor intervenções específicas para cada aluno têm potencial de impacto direto nos índices de aprovação e na qualidade do ensino.

Este projeto investiga a aplicação de LLMs integrados à técnica de RAG para a geração automática de planos de estudo personalizados, considerando:

- O histórico de desempenho do aluno (notas por bimestre);
- O conteúdo curricular previsto para a disciplina e período;
- A capacidade de geração de texto dos modelos de linguagem.

A hipótese central é que a combinação de recuperação de conteúdo contextual (RAG) com a capacidade generativa dos LLMs produz planos de estudo mais aderentes ao currículo do que prompts sem contexto.

---

## 2. Arquitetura do Sistema

```
┌─────────────────────────────────────────────────────────────┐
│                     PROFESSOR (WhatsApp)                     │
└───────────────────────────┬─────────────────────────────────┘
                            │ HTTP Webhook (Z-API)
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                     Flask Application                        │
│  ┌─────────────┐   ┌──────────────┐   ┌──────────────────┐  │
│  │  /webhook   │   │  /api/chat   │   │       /          │  │
│  │ (WhatsApp)  │   │  (Web Test)  │   │  (Web Interface) │  │
│  └──────┬──────┘   └──────┬───────┘   └──────────────────┘  │
└─────────┼────────────────┼────────────────────────────────-─┘
          │                │
          ▼                ▼
┌─────────────────────────────────────────────────────────────┐
│              Agente Conversacional (agent.py)                │
│                                                             │
│  ┌─────────────────────────────────────────────────────┐   │
│  │  Máquina de Estados por Sessão (isolada por phone)  │   │
│  │                                                     │   │
│  │  None → escolher_modelo → inicial                   │   │
│  │       → confirmando_disciplina                      │   │
│  │       → confirmando_turma                           │   │
│  │       → confirmando_opcao                           │   │
│  │       → pedir_nome / listando_dificuldades          │   │
│  │       → confirmando_bimestre_plano                  │   │
│  │       → apos_plano                                  │   │
│  └─────────────────────────────────────────────────────┘   │
│                         │                                   │
│            ┌────────────┴────────────┐                      │
│            ▼                         ▼                      │
│  ┌──────────────────┐    ┌───────────────────────────┐      │
│  │  Notas_alunos    │    │      RAG Retriever         │      │
│  │  .csv (pandas)   │    │  (aulas_todas_materias     │      │
│  │                  │    │   .csv + TF-like scoring)  │      │
│  └──────────────────┘    └────────────┬──────────────┘      │
│                                       │                     │
└───────────────────────────────────────┼─────────────────────┘
                                        │ prompt + contexto
                                        ▼
                          ┌─────────────────────────┐
                          │    LLM Provider          │
                          │  ┌───────┐ ┌────────┐   │
                          │  │ Groq  │ │Gemini  │   │
                          │  │LLaMA  │ │        │   │
                          │  └───────┘ └────────┘   │
                          │  ┌───────┐              │
                          │  │OpenAI │              │
                          │  │GPT-4o │              │
                          │  └───────┘              │
                          └────────────┬────────────┘
                                       │ plano gerado
                                       ▼
                          ┌─────────────────────────┐
                          │   Geração de PDF (FPDF)  │
                          └────────────┬────────────┘
                                       │
                                       ▼
                          ┌─────────────────────────┐
                          │  Envio via Z-API         │
                          │  (WhatsApp)              │
                          └─────────────────────────┘
```

---

## 3. Tecnologias Utilizadas

| Categoria | Tecnologia | Versão | Finalidade |
|---|---|---|---|
| Framework Web | Flask | 3.1.2 | Servidor HTTP, Webhook, API REST |
| LLM — Groq | LLaMA 3.3 70B | — | Geração de planos de estudo |
| LLM — Google | Gemini 2.0 Flash | — | Geração de planos de estudo |
| LLM — OpenAI | GPT-4o-mini | — | Geração de planos de estudo |
| RAG / Dados | Pandas + NumPy | 2.3.3 / 2.2.6 | Recuperação e ranking de conteúdo curricular |
| NLP | spaCy | 3.8.11 | Reconhecimento de entidades (nomes de alunos) |
| Geração de PDF | FPDF | 1.7.2 | Produção do plano de aula em PDF |
| Mensageria | Z-API (REST) | — | Integração WhatsApp |
| Normalização | Unidecode | 1.4.0 | Remoção de acentos para comparação |
| Configuração | python-dotenv | 1.2.1 | Gerenciamento de variáveis de ambiente |
| Testes | pytest | 9.1.1 | Suíte de testes unitários e de integração |

---

## 4. Estrutura do Projeto

```
projeto/
│
├── app/
│   ├── agent/
│   │   ├── agent.py              # Agente conversacional (máquina de estados)
│   │   ├── plano_base.py         # Interface com o módulo RAG
│   │   ├── rag/
│   │   │   ├── __init__.py
│   │   │   └── retriever.py      # Recuperação curricular via TF-like + NumPy
│   │   └── llm/
│   │       ├── base.py           # Classe abstrata LLMBase
│   │       ├── factory.py        # Fábrica de provedores LLM
│   │       └── models/
│   │           ├── groq_agent.py
│   │           ├── openai_agent.py
│   │           ├── gemini_agent.py
│   │           └── system_prompt.py
│   │
│   ├── generate_pdf/
│   │   └── generate_pdf.py       # Geração de PDF com FPDF
│   │
│   ├── zap/
│   │   └── zapi.py               # Integração com Z-API (WhatsApp)
│   │
│   └── routes/
│       └── __init__.py
│
├── tests/
│   ├── test_rag_retriever.py     # Testes unitários: RAG
│   ├── test_agent_utils.py       # Testes unitários: funções do agente
│   ├── test_agent_flow.py        # Testes unitários: fluxo conversacional
│   ├── test_pdf_generator.py     # Testes unitários: geração de PDF
│   ├── test_plano_base.py        # Testes unitários: plano_base
│   └── integration/
│       ├── test_agent_rag_pipeline.py   # Integração: Agente ↔ RAG
│       ├── test_api_flask.py            # Integração: Flask ↔ Agente
│       └── test_full_pipeline.py        # Integração: pipeline completo
│
├── templates/
│   └── chat.html                 # Interface web de teste
│
├── static/
│   └── pdfs/                     # PDFs gerados (removidos após envio)
│
├── bases/
│   ├── conteudo/
│   │   ├── matematica/           # 22 planos de aula em PDF (Matemática)
│   │   └── portugues/            # 21 planos de aula em PDF (Português)
│   └── notas/                    # Mapas de notas por disciplina (13 matérias)
│
├── aulas_todas_materias.csv      # Base curricular indexada pelo RAG (295 registros)
├── Notas_alunos.csv              # Notas dos alunos por bimestre (336 registros)
├── run.py                        # Ponto de entrada da aplicação Flask
├── .env                          # Variáveis de ambiente (não versionado)
└── requirements.txt
```

---

## 5. Instalação e Configuração

### Pré-requisitos

- Python 3.10+
- Conta ativa em ao menos um dos provedores: Groq, OpenAI ou Google AI Studio
- Conta Z-API para integração WhatsApp (opcional para testes via interface web)
- ngrok ou similar para expor o servidor localmente (necessário para o webhook do WhatsApp)

### Instalação

```bash
# 1. Clone o repositório
git clone <url-do-repositorio>
cd projeto

# 2. Crie e ative o ambiente virtual
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/Mac

# 3. Instale as dependências
pip install -r requirements.txt

# 4. Baixe o modelo de NLP para português
python -m spacy download pt_core_news_sm
```

---

## 6. Variáveis de Ambiente

Crie um arquivo `.env` na raiz do projeto com as seguintes variáveis:

```env
# ── Provedores de LLM ──────────────────────────────────────────
LLM_PROVIDER=groq                          # Provider padrão: groq | gemini | openai

GROQ_API_KEY=sua_chave_groq
GROQ_MODEL=llama-3.3-70b-versatile

GEMINI_API_KEY=sua_chave_gemini
GEMINI_MODEL=gemini-2.0-flash

OPENAI_API_KEY=sua_chave_openai
OPENAI_MODEL=gpt-4o-mini

# ── Dados ──────────────────────────────────────────────────────
NOTAS_ALUNOS=Notas_alunos.csv
PLANOS_CSV=aulas_todas_materias.csv

# ── Servidor / WhatsApp ────────────────────────────────────────
BASE_URL=https://seu-subdominio.ngrok-free.app   # URL pública para servir PDFs

ZAPI_INSTANCE=sua_instancia
ZAPI_TOKEN=seu_token
ZAPI_CLIENT_TOKEN=seu_client_token
```

> **Nota:** O arquivo `.env` não deve ser versionado. Adicione-o ao `.gitignore`.

---

## 7. Execução

### Servidor de desenvolvimento

```bash
python run.py
```

O servidor inicia na porta **5050**. Acesse:

- **Interface web de teste:** `http://localhost:5050`
- **Webhook WhatsApp:** `http://localhost:5050/webhook` (configurar na Z-API)

### Expondo localmente com ngrok (para WhatsApp)

```bash
ngrok http 5050
```

Copie a URL gerada (ex.: `https://4921-xxx.ngrok-free.app`) e:
1. Configure-a como `BASE_URL` no `.env`
2. Registre `<BASE_URL>/webhook` como webhook na Z-API

---

## 8. Fluxo Conversacional no WhatsApp

O agente é implementado como uma **máquina de estados por sessão**, isolada por número de telefone. Cada professor possui sua própria sessão independente.

```
┌──────────────────────────────────────────────────────┐
│  INÍCIO                                              │
│  "Qual modelo de IA deseja usar?"                    │
│  1 - Gemini  2 - Groq (LLaMA)  3 - OpenAI (GPT)     │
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
│  "Qual turma?"   1 - 1A  2 - 1B  ...                 │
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
│ "Nome do aluno?"  │    │ Lista de alunos com nota < 6 │
│                   │    │ Ex: João — 1º Bim: 4.5       │
│ Busca por nome    │    │     Maria — 2º Bim: 3.8      │
│ parcial (spaCy +  │    └──────────────┬──────────────┘
│ normalização)     │                   │ seleciona aluno
└─────────┬─────────┘                   │
          │ aluno encontrado            │
          ▼                            ▼
┌──────────────────────────────────────────────────────┐
│  Bimestres com nota < 6.0                            │
│  (auto-selecionado se apenas 1 bimestre)             │
│  1 - 2º Bimestre (nota: 3.8)                         │
│  2 - 4º Bimestre (nota: 4.2)                         │
└────────────────────┬─────────────────────────────────┘
                     │ seleciona bimestre
                     ▼
┌──────────────────────────────────────────────────────┐
│  RAG recupera conteúdo curricular do bimestre        │
│  LLM gera plano personalizado                        │
│  PDF gerado e enviado via WhatsApp                   │
└────────────────────┬─────────────────────────────────┘
                     │
                     ▼
┌──────────────────────────────────────────────────────┐
│  "Deseja fazer outra consulta?"  1 - Sim  2 - Não    │
└──────────────────────────────────────────────────────┘
```

---

## 9. Implementação do RAG

### Conceito

A técnica de *Retrieval-Augmented Generation* (RAG) combina dois componentes:

1. **Recuperação (*Retrieval*):** busca de trechos relevantes em uma base de conhecimento externa;
2. **Geração (*Generation*):** uso do LLM para produzir texto com base nos trechos recuperados.

Neste projeto, a base de conhecimento é o arquivo `aulas_todas_materias.csv`, que contém o conteúdo curricular de todas as aulas de Matemática e Português organizadas por bimestre.

### Implementação (`app/agent/rag/retriever.py`)

O módulo RAG foi implementado **sem dependências externas de embedding** (sem FAISS, sem sentence-transformers), utilizando:

1. **Pré-processamento:** normalização de texto (remoção de acentos via Unidecode, conversão para minúsculas) e tokenização em conjuntos de palavras (*bag-of-words*);

2. **Indexação:** o CSV é carregado uma única vez em memória (*cache*) com colunas pré-calculadas de tokens (`set[str]`);

3. **Recuperação:** para uma dada consulta (bimestre + matéria + contexto do aluno), os registros são filtrados por bimestre e matéria e então ranqueados por **pontuação de sobreposição de palavras-chave**:

$$score(d, q) = \frac{|tokens(d) \cap tokens(q)|}{|tokens(q)|}$$

onde $d$ é um registro (aula) e $q$ é a *query* composta pelo contexto do aluno;

4. **Agregação:** os *top-k* registros mais relevantes são concatenados e inseridos no prompt enviado ao LLM.

### Comparação com RAG tradicional

| Aspecto | RAG Tradicional | Implementação neste projeto |
|---|---|---|
| Embedding | Modelos densos (BERT, etc.) | TF-like (sobreposição de tokens) |
| Índice vetorial | FAISS, Chroma, Pinecone | NumPy (operações em conjuntos) |
| Dependências | sentence-transformers, faiss-cpu | Apenas pandas + numpy |
| Adequação | Corpus grande e heterogêneo | Corpus pequeno e estruturado |

A escolha por uma abordagem léxica simplificada foi motivada pelo tamanho reduzido do corpus (295 registros) e pela alta estruturação do conteúdo curricular, que torna a correspondência por palavras-chave suficientemente precisa para o domínio educacional.

---

## 10. Módulos e Componentes

### `app/agent/agent.py` — Agente Conversacional

Implementa a máquina de estados do fluxo conversacional. Funções principais:

| Função | Descrição |
|---|---|
| `chat_agent_response(msg, phone)` | Ponto de entrada; roteia a mensagem para o estado atual da sessão |
| `_session(phone)` | Retorna ou cria a sessão isolada para o número de telefone |
| `_reset(phone, manter_llm)` | Limpa a sessão; preserva o LLM se solicitado |
| `_buscar_aluno(nome, disc, turma)` | Busca alunos por nome parcial com normalização |
| `_bims_abaixo(row)` | Retorna bimestres com nota < 6.0 |
| `_listar_com_dificuldade(disc, turma)` | Lista todos os alunos com pelo menos uma nota < 6.0 |
| `_gerar_plano(session)` | Monta o prompt com contexto RAG e chama o LLM |

### `app/agent/rag/retriever.py` — Recuperador RAG

| Função | Descrição |
|---|---|
| `recuperar_conteudo(bimestre, materia, query_extra, top_k)` | Retorna os *top-k* trechos curriculares mais relevantes |
| `_carregar()` | Carrega e indexa o CSV em memória (singleton) |
| `_score(tokens_doc, query_tokens)` | Calcula a pontuação de relevância por sobreposição |

### `app/agent/llm/` — Provedores LLM

Implementa o padrão *Factory* + *Strategy*:

- `LLMBase` (classe abstrata): define a interface `gerar_texto()` e `gerar_texto_com_historico()`
- `GroqAgent`, `GeminiAgent`, `OpenAIAgent`: implementações concretas
- `get_llm_agent(provider)`: fábrica que instancia o provedor correto

### `app/generate_pdf/generate_pdf.py` — Geração de PDF

Converte o plano gerado pelo LLM em PDF utilizando FPDF, com suporte a:
- Formatação Markdown básica (`**negrito**`, `*itálico*`)
- Cabeçalho com título e data
- Rodapé com numeração de páginas
- Limpeza automática após envio (10 segundos)

---

## 11. Interface Web de Teste

Uma interface de chat é disponibilizada em `http://localhost:5050` para testar o agente sem necessidade do WhatsApp.

**Características:**
- Layout inspirado no WhatsApp
- Sessão isolada por aba do navegador (UUID aleatório)
- Botão para baixar o PDF gerado diretamente no chat
- Botão "Nova sessão" para reiniciar a conversa
- Coexistência com o webhook do WhatsApp (sessões completamente independentes)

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

---

## 13. Testes

O projeto conta com **137 testes** distribuídos em duas categorias.

### Testes Unitários (`tests/`)

Testam cada componente de forma isolada, com dependências externas mockadas.

```bash
python -m pytest tests/ -v
```

| Arquivo | Testes | Componente |
|---|---|---|
| `test_rag_retriever.py` | 22 | Normalização, tokenização, scoring, recuperação |
| `test_agent_utils.py` | 35 | Sessões, menus, busca, notas, formatação |
| `test_agent_flow.py` | 15 | Fluxo conversacional completo (LLM e PDF mockados) |
| `test_pdf_generator.py` | 14 | Normalização de texto e geração de PDF |
| `test_plano_base.py` | 8 | Interface com o módulo RAG |

### Testes de Integração (`tests/integration/`)

Testam múltiplos componentes reais em conjunto. Apenas o LLM é mockado para evitar custo de API.

```bash
python -m pytest tests/integration/ -v
```

| Arquivo | Testes | Integração |
|---|---|---|
| `test_agent_rag_pipeline.py` | 9 | Agente ↔ RAG: verifica que o prompt contém conteúdo curricular real |
| `test_api_flask.py` | 17 | Flask ↔ Agente: testa todas as rotas HTTP |
| `test_full_pipeline.py` | 11 | Pipeline completo: navegação → RAG → PDF em disco |

### Executar todos os testes

```bash
python -m pytest tests/ -v
```

**Resultado esperado:** `137 passed` em aproximadamente 3 segundos.

---

## 14. Fontes de Dados

### `Notas_alunos.csv`

Contém o histórico de desempenho dos alunos.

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
| `status` | string | Situação (Aprovado, Transferido, etc.) |

**Dimensões:** 336 registros × 11 colunas · Encoding: UTF-8

### `aulas_todas_materias.csv`

Base de conhecimento curricular utilizada pelo módulo RAG.

| Campo | Tipo | Descrição |
|---|---|---|
| `ano` | int | Ano letivo da aula |
| `bimestre` | int | Bimestre (1 a 4) |
| `materia` | string | Disciplina (`matematica`, `portugues`) |
| `data` | string | Data da aula |
| `texto` | string | Conteúdo curricular completo da aula |

**Dimensões:** 295 registros × 5 colunas · Encoding: latin-1

---

## 15. Limitações e Trabalhos Futuros

### Limitações atuais

- **Cobertura curricular:** o módulo RAG cobre apenas Matemática e Português; as demais disciplinas geram planos sem contexto curricular estruturado;
- **Escalabilidade do RAG:** a abordagem léxica (TF-like) é adequada para o corpus atual, mas tende a degradar com corpora maiores e mais heterogêneos — recomenda-se a adoção de embeddings densos (*sentence-transformers*, *text-embedding-3-small*) em trabalhos futuros;
- **Persistência de sessão:** o estado conversacional é armazenado em memória; uma reinicialização do servidor encerra todas as sessões ativas;
- **Concorrência:** a proteção contra condições de corrida em sessões simultâneas depende do GIL do CPython; para ambientes de produção, recomenda-se o uso de armazenamento externo (Redis).

### Trabalhos futuros

1. **RAG com embeddings densos:** substituição do scoring léxico por modelos de embedding semântico para maior generalização;
2. **Expansão curricular:** inclusão de conteúdo para todas as disciplinas presentes no `Notas_alunos.csv`;
3. **Persistência em banco de dados:** armazenamento de sessões e histórico de planos gerados em SQLite ou PostgreSQL;
4. **Dashboard web:** painel para visualização de turmas, desempenho agregado e histórico de planos gerados por professor;
5. **Avaliação automática:** métricas quantitativas (BLEU, ROUGE, BERTScore) para avaliação da qualidade dos planos gerados em função do contexto RAG fornecido.

---

## Licença

Este projeto foi desenvolvido para fins acadêmicos no contexto de Trabalho de Conclusão de Curso. Todos os dados utilizados são fictícios ou anonimizados.
