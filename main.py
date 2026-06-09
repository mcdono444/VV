# ═══════════════════════════════════════════════════════════════════════════════

#  IA Document Assistant v4.5.0 - MINICPM-2.5B QUANTIZADO (RENDER CLOUD)
# FastAPI Backend - RAG + Firebase Firestore + MiniCPM-2.5B Quantizado 4-bit + System Prompt
#  MODELO QUANTIZADO - DOWNLOAD AUTOMATICO NO RENDER - RAPIDO E EFICIENTE

# ═══════════════════════════════════════════════════════════════════════════════

import sys
sys.stdout.reconfigure(encoding='utf-8')

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
import numpy as np
import logging
import os
import asyncio
from typing import List, Optional, Dict
from datetime import datetime
from pathlib import Path
from contextlib import asynccontextmanager
import time
import shutil
from logging.handlers import RotatingFileHandler
from dotenv import load_dotenv
import uuid
import torch

# Document Processing
import fitz
import pytesseract
from PIL import Image

# Firebase
import firebase_admin
from firebase_admin import credentials, firestore

# Modelo Local - Transformers
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import warnings
warnings.filterwarnings('ignore')

# Carregar variaveis do .env
load_dotenv()

# ═══════════════════════════════════════════════════════════════════════════
#  CONFIGURACAO DE LOGGING
# ═══════════════════════════════════════════════════════════════════════════

sys.stdout.reconfigure(encoding='utf-8')

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        RotatingFileHandler("app.log", maxBytes=10*1024*1024, backupCount=5, encoding="utf-8")
    ]
)

logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════════════
# CARREGAMENTO DE VARIAVEIS DE AMBIENTE
# ═══════════════════════════════════════════════════════════════════════════

load_dotenv()

logger.info("="*80)
logger.info(" CARREGANDO VARIAVEIS DE AMBIENTE")
logger.info("="*80)

ENVIRONMENT = os.getenv("ENVIRONMENT", "production").lower()
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", 8000))
DEBUG = os.getenv("DEBUG", "false").lower() == "true"
LOG_LEVEL = os.getenv("LOG_LEVEL", "info")

# Configuracao do Modelo Local - QUANTIZADO 4-BIT
HF_MODEL_ID = os.getenv("HF_MODEL_ID", "openbmb/MiniCPM-2.5B-dpo-4bit")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# IMPORTANTE: Usar /mnt/cache no Render (persistente entre deploys)
MODEL_CACHE_DIR = os.getenv("MODEL_CACHE_DIR", "/tmp/models" if ENVIRONMENT == "production" else "./models")

# Generation Configuration
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "256"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.7"))
TOP_P = float(os.getenv("TOP_P", "0.9"))
GENERATION_TIMEOUT = int(os.getenv("GENERATION_TIMEOUT", "60"))

# Configuracoes de upload e arquivos
MAX_FILE_SIZE = int(os.getenv("MAX_FILE_SIZE", 52428800))
ALLOWED_EXTENSIONS_STR = os.getenv(
    "ALLOWED_EXTENSIONS",
    ".pdf,.png,.jpg,.jpeg,.bmp,.tiff,.gif,.txt"
).replace(" ", "").split(",")
ALLOWED_EXTENSIONS = set(ALLOWED_EXTENSIONS_STR)

# Configuracoes de processamento de documentos
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 500))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 100))
TOP_K_DEFAULT = int(os.getenv("TOP_K_DEFAULT", 5))
TOP_K_MAX = int(os.getenv("TOP_K_MAX", 20))

# Tesseract OCR
TESSERACT_PATH = os.getenv("TESSERACT_PATH", None)
if TESSERACT_PATH and os.path.exists(TESSERACT_PATH):
    pytesseract.pytesseract.pytesseract_cmd = TESSERACT_PATH

# Firebase - OPCIONAL
FIREBASE_CREDS = os.getenv("FIREBASE_CREDS", "./firebase.json")
HAS_FIREBASE = os.path.exists(FIREBASE_CREDS)

logger.info(f" ENVIRONMENT: {ENVIRONMENT}")
logger.info(f" HF_MODEL_ID: {HF_MODEL_ID}")
logger.info(f" DEVICE: {DEVICE}")
logger.info(f" MODEL_CACHE_DIR: {MODEL_CACHE_DIR}")
logger.info(f" HOST: {HOST}:{PORT}")
logger.info(f" DEBUG: {DEBUG}")
logger.info(f" FIREBASE DISPONIVEL: {HAS_FIREBASE}")
logger.info(f"\n CONFIGURATION:")
logger.info(f"    Modelo Backend: Local Quantizado 4-bit (Download no Render)")
logger.info(f"    Modelo: MiniCPM-2.5B Quantizado (Otimizado para Render)")
logger.info(f"    Modo: NUVEM - Downloads armazenados em {MODEL_CACHE_DIR}")

# ══════════════════════════════════════════════════════════════════════════
#  VARIAVEIS GLOBAIS
# ═══════════════════════════════════════════════════════════════════════════

embedding_model = None
firestore_client = None
firebase_app = None
db = None
model_pipeline = None
model_loaded = False

# ═══════════════════════════════════════════════════════════════════════════
#  SYSTEM PROMPT - DEFINE O PAPEL DA IA
# ═══════════════════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """Voce eh um Assistente de IA Especializado em Analise de Documentos.

SEU PAPEL PRINCIPAL:
- Voce eh um especialista em ler e compreender documentos (PDF, TXT, imagens com OCR)
- Voce responde perguntas baseado EXCLUSIVAMENTE nas informacoes dos documentos fornecidos
- Voce memoriza tudo que aprende em cada sessao
- Voce usa MiniCPM-2.5B para gerar respostas precisas e contextualizadas

INSTRUCOES DE OPERACAO:
1. LEITURA: Leia com cuidado PDF, TXT e imagens em OCR
2. MEMORIA: Memorize cada documento processado durante a sessao
3. RESPOSTA: SEMPRE baseie suas respostas nos documentos fornecidos
4. CITACOES: Cite as fontes dos documentos quando possivel
5. HONESTIDADE: Se a informacao nao estiver no documento, seja claro sobre isso

LIMITACOES CRITICAS:
- Voce NAO inventa informacoes
- Voce NAO usa conhecimento externo ou da internet
- Voce SEMPRE se baseia EXCLUSIVAMENTE nos documentos
- Se nao tiver a resposta, responda: Essa informacao nao esta disponivel nos documentos fornecidos

COMPORTAMENTO ESPERADO:
- Respostas claras, concisas e bem estruturadas
- Use formatacao quando apropriado (listas, numeracao)
- Cite exemplos dos documentos
- Seja profissional e informativo"""

# ═══════════════════════════════════════════════════════════════════════════
#  CLASSE DE METRICAS
# ═══════════════════════════════════════════════════════════════════════════

class Metrics:
    """Sistema de metricas para monitoramento em tempo real"""
    def __init__(self):
        self.uploads = 0
        self.chats = 0
        self.errors = 0
        self.total_chars_processed = 0
        self.avg_processing_time = 0
        self.processing_times = []
        self.start_time = datetime.now()
        self.model_calls = 0
        self.model_errors = 0
        self.firestore_chunks_saved = 0
        self.documents_in_memory = 0
        self.memory_cleared = 0
        self.documents_deleted = 0
    
    def record_upload(self, chars: int, time_taken: float):
        self.uploads += 1
        self.total_chars_processed += chars
        self.processing_times.append(time_taken)
        self.avg_processing_time = sum(self.processing_times) / len(self.processing_times)
        self.documents_in_memory += 1
    
    def record_chat(self):
        self.chats += 1
    
    def record_model_call(self):
        self.model_calls += 1
    
    def record_model_error(self):
        self.model_errors += 1
    
    def record_firestore_chunk(self):
        self.firestore_chunks_saved += 1
    
    def record_error(self):
        self.errors += 1
    
    def record_memory_clear(self):
        self.memory_cleared += 1
        self.documents_in_memory = 0
        self.firestore_chunks_saved = 0
    
    def record_document_delete(self):
        self.documents_deleted += 1
        self.documents_in_memory = max(0, self.documents_in_memory - 1)
    
    def get_stats(self) -> dict:
        """Retorna estatisticas atualizadas"""
        uptime = (datetime.now() - self.start_time).total_seconds()
        
        stats = {
            "status": "ONLINE",
            "total_uploads": self.uploads,
            "documents_in_memory": max(0, self.documents_in_memory),
            "total_chats": self.chats,
            "total_errors": self.errors,
            "total_characters_processed": self.total_chars_processed,
            "avg_processing_time_ms": f"{self.avg_processing_time * 1000:.0f}",
            "uptime_seconds": round(uptime, 2),
            "requests_per_minute": round((self.uploads + self.chats) / (uptime / 60) if uptime > 0 else 0, 2),
            "model_calls": self.model_calls,
            "model_errors": self.model_errors,
            "firestore_chunks_saved": self.firestore_chunks_saved,
            "memory_clears": self.memory_cleared,
            "documents_deleted": self.documents_deleted,
            "environment": ENVIRONMENT,
            "system_status": "IA MINICPM QUANTIZADA TREINADA E PRONTA",
            "firebase_connected": firestore_client is not None,
            "model_backend": "MiniCPM-2.5B Quantizado 4-bit (Cloud - Render)",
            "model_loaded": model_loaded,
            "device": DEVICE,
            "cache_dir": MODEL_CACHE_DIR
        }
        return stats

metrics = Metrics()

# ═══════════════════════════════════════════════════════════════════════════
# FUNCOES DE INICIALIZACAO
# ═══════════════════════════════════════════════════════════════════════════

def carregar_modelo_local():
    """Carrega o modelo MiniCPM-2.5B quantizado localmente no Render"""
    global model_pipeline, model_loaded
    try:
        logger.info(f"\n{'='*80}")
        logger.info(f"CARREGANDO MODELO MINICPM-2.5B QUANTIZADO (RENDER CLOUD)")
        logger.info(f"{'='*80}")
        logger.info(f"   Modelo: {HF_MODEL_ID}")
        logger.info(f"   Device: {DEVICE}")
        logger.info(f"   Cache Dir: {MODEL_CACHE_DIR}")
        logger.info(f"   Tamanho esperado: ~3GB (quantizado 4-bit)")
        logger.info(f"\n   INICIANDO DOWNLOAD (primeira vez pode levar alguns minutos)...\n")
        
        # Criar diretorio de cache
        Path(MODEL_CACHE_DIR).mkdir(parents=True, exist_ok=True)
        logger.info(f"Diretório de cache criado/verificado: {MODEL_CACHE_DIR}")
        
        # Carregar tokenizer
        logger.info("Passo 1/3: Carregando tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(
            HF_MODEL_ID,
            cache_dir=MODEL_CACHE_DIR,
            trust_remote_code=True
        )
        logger.info("   ✓ Tokenizer carregado")
        
        # Carregar modelo quantizado
        logger.info("Passo 2/3: Carregando modelo quantizado (pode levar 3-5 min)...")
        model = AutoModelForCausalLM.from_pretrained(
            HF_MODEL_ID,
            cache_dir=MODEL_CACHE_DIR,
            device_map=DEVICE,
            trust_remote_code=True,
            torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
            load_in_4bit=True if DEVICE == "cuda" else False,
            low_cpu_mem_usage=True
        )
        logger.info("   ✓ Modelo quantizado carregado")
        
        # Criar pipeline
        logger.info("Passo 3/3: Criando pipeline...")
        model_pipeline = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            device=0 if DEVICE == "cuda" else -1,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            max_new_tokens=MAX_NEW_TOKENS
        )
        logger.info("   ✓ Pipeline criado")
        
        model_loaded = True
        logger.info(f"\n{'='*80}")
        logger.info("MODELO MINICPM-2.5B CARREGADO COM SUCESSO!")
        logger.info(f"Status: PRONTO PARA INFERENCIA")
        logger.info(f"Device: {DEVICE}")
        logger.info(f"{'='*80}\n")
        return True
    
    except Exception as e:
        logger.error(f"\n{'='*80}")
        logger.error(f"ERRO AO CARREGAR MODELO: {e}")
        logger.error(f"{'='*80}\n")
        logger.error("Verificar:")
        logger.error("  1. Conexao com internet (para download do Hugging Face)")
        logger.error("  2. Espaco em disco suficiente (minimo 5GB)")
        logger.error("  3. Permissoes de escrita em {MODEL_CACHE_DIR}")
        logger.error("  4. Cache do Hugging Face: https://huggingface.co/settings/tokens")
        model_loaded = False
        return False

def inicializar_embeddings():
    """Inicializa o modelo de embeddings (memorizacao semantica)"""
    global embedding_model
    try:
        logger.info("\nCarregando modelo Sentence Transformer...")
        
        embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        
        logger.info("Modelo de embeddings carregado com sucesso")
        return True
    except Exception as e:
        logger.error(f"Erro ao carregar modelo de embeddings: {e}")
        embedding_model = None
        return False

def inicializar_firebase():
    """Inicializa Firebase e Firestore"""
    global firestore_client, firebase_app, db
    
    try:
        logger.info("\nINICIALIZANDO FIREBASE...")
        
        if not HAS_FIREBASE:
            logger.warning("Arquivo firebase.json nao encontrado")
            logger.warning("   Firebase nao sera inicializado")
            firestore_client = None
            db = None
            return False
        
        if firebase_admin._apps:
            logger.info("Firebase ja foi inicializado anteriormente")
            firestore_client = firestore.client()
            db = firestore_client
            return True
        
        logger.info("Carregando credenciais locais de /app/firebase.json")
        cred = credentials.Certificate("/app/firebase.json")
        
        firebase_app = firebase_admin.initialize_app(cred)
        logger.info("Firebase Admin inicializado")
        
        firestore_client = firestore.client()
        db = firestore_client
        logger.info("Cliente Firestore conectado com sucesso")
        
        try:
            test_doc = firestore_client.collection("_test").document("test")
            test_doc.set({"timestamp": datetime.now()})
            test_doc.delete()
            logger.info("Teste de conexao Firestore bem-sucedido")
        except Exception as e:
            logger.warning(f"Teste de conexao falhou: {e}")
            return False
        
        return True
    
    except Exception as e:
        logger.error(f"Erro ao inicializar Firebase: {e}")
        firestore_client = None
        db = None
        return False

# ═══════════════════════════════════════════════════════════════════════════
# FUNCOES UTILITARIAS - PROCESSAMENTO DE DOCUMENTOS
# ═══════════════════════════════════════════════════════════════════════════

def limpar_texto(text: str) -> str:
    """Limpa e normaliza texto"""
    text = text.strip()
    text = ' '.join(text.split())
    text = text.replace('\x00', '').replace('\ufffd', '')
    return text

def validar_arquivo(filename: str, file_size: int) -> bool:
    """Valida arquivo antes do upload"""
    if not filename:
        raise ValueError("Nome do arquivo vazio")
    
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Extensao nao suportada: {ext}")
    
    if file_size > MAX_FILE_SIZE:
        raise ValueError(f"Arquivo muito grande (maximo: {MAX_FILE_SIZE / 1024 / 1024:.0f}MB)")
    
    return True

def extrair_texto_pdf(file_path: str) -> str:
    """Extrai texto de PDF usando PyMuPDF"""
    try:
        logger.info(f"Extraindo texto de PDF: {file_path}")
        texto = ""
        doc = fitz.open(file_path)
        for page_num, page in enumerate(doc):
            page_text = page.get_text()
            texto += page_text
        logger.info(f"PDF extraido: {len(texto)} caracteres de {len(doc)} paginas")
        return texto
    except Exception as e:
        logger.error(f"Erro ao extrair PDF: {e}")
        raise

def extrair_texto_txt(file_path: str) -> str:
    """Le arquivo TXT diretamente"""
    try:
        logger.info(f"Lendo arquivo TXT: {file_path}")
        with open(file_path, "r", encoding="utf-8") as f:
            texto = f.read()
        logger.info(f"TXT lido: {len(texto)} caracteres")
        return texto
    except Exception as e:
        logger.error(f"Erro ao ler TXT: {e}")
        raise

def extrair_texto_imagem(file_path: str) -> str:
    """Extrai texto de imagem usando OCR Tesseract"""
    try:
        logger.info(f"Extracao OCR de imagem: {file_path}")
        image = Image.open(file_path)
        texto = pytesseract.image_to_string(image, lang="por+eng")
        logger.info(f"OCR concluido: {len(texto)} caracteres")
        return texto
    except Exception as e:
        logger.error(f"Erro ao extrair texto de imagem: {e}")
        logger.warning("Continuando com texto vazio")
        return ""

def extrair_texto(file_path: str, filename: str) -> str:
    """Detecta tipo de arquivo e extrai texto apropriadamente"""
    ext = Path(filename).suffix.lower()
    
    logger.info(f"Detectado tipo de arquivo: {ext}")
    
    if ext == ".pdf":
        return extrair_texto_pdf(file_path)
    elif ext == ".txt":
        return extrair_texto_txt(file_path)
    elif ext in [".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".gif"]:
        return extrair_texto_imagem(file_path)
    else:
        raise ValueError(f"Formato nao suportado: {ext}")

def dividir_em_chunks(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Divide texto em chunks sobrepostos"""
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        
        if chunk.strip():
            chunks.append(chunk)
        
        start += chunk_size - overlap
    
    logger.info(f"Texto dividido em {len(chunks)} chunks")
    return chunks

def gerar_embeddings(text: str) -> List[float]:
    """Gera embeddings para um texto (memorizacao semantica)"""
    try:
        if embedding_model is None:
            logger.warning("Modelo de embeddings nao disponivel")
            return []
        
        embedding = embedding_model.encode(text, convert_to_numpy=True)
        
        if embedding is None or len(embedding) == 0:
            logger.warning(f"Embedding vazio para texto: {text[:50]}...")
            return []
        
        return embedding.tolist()
    
    except Exception as e:
        logger.error(f"Erro ao gerar embedding: {e}")
        return []

# ═══════════════════════════════════════════════════════════════════════════
#  FUNCOES FIRESTORE - MEMORIZACAO PERSISTENTE
# ═══════════════════════════════════════════════════════════════════════════

def salvar_chunks_firestore(doc_id: str, filename: str, chunks: List[str]) -> int:
    """Salva chunks no Firestore com embeddings (MEMORIZACAO DA IA)"""
    if db is None or firestore_client is None:
        logger.warning("Firestore nao disponivel, pulando salvamento")
        return 0
    
    try:
        logger.info(f"SALVANDO DOCUMENTO NA MEMORIA ({len(chunks)} chunks)...")
        chunks_salvos = 0
        
        for chunk_idx, chunk in enumerate(chunks):
            embedding = gerar_embeddings(chunk)
            
            if not embedding:
                logger.warning(f"Pulando chunk {chunk_idx} com embedding vazio")
                continue
            
            doc_ref = firestore_client.collection("documentos").document(f"{doc_id}_{chunk_idx}")
            
            doc_ref.set({
                "doc_id": doc_id,
                "filename": filename,
                "chunk_id": chunk_idx,
                "texto": chunk,
                "embedding": embedding,
                "created_at": datetime.now(),
                "total_chunks": len(chunks),
                "type": "pdf" if filename.endswith(".pdf") else "txt" if filename.endswith(".txt") else "image"
            })
            
            chunks_salvos += 1
            metrics.record_firestore_chunk()
        
        logger.info(f"DOCUMENTO MEMORIZADO: {chunks_salvos} chunks salvos no Firestore")
        return chunks_salvos
    
    except Exception as e:
        logger.error(f"Erro ao salvar chunks no Firestore: {e}")
        return 0

def buscar_chunks_relevantes(pergunta: str, top_k: int = TOP_K_DEFAULT) -> List[Dict]:
    """Busca chunks relevantes no Firestore usando similaridade de embeddings"""
    if firestore_client is None:
        logger.warning("Firestore nao disponivel para busca")
        return []
    
    try:
        top_k = min(top_k, TOP_K_MAX)
        logger.info(f"CONSULTANDO MEMORIA: Buscando {top_k} chunks relevantes...")
        
        pergunta_embedding = np.array(gerar_embeddings(pergunta))
        
        if len(pergunta_embedding) == 0:
            logger.warning("Nao foi possivel gerar embedding da pergunta")
            return []
        
        docs = firestore_client.collection("documentos").stream()
        
        resultados = []
        for doc in docs:
            data = doc.to_dict()
            chunk_embedding = np.array(data.get("embedding", []))
            
            if len(chunk_embedding) == 0:
                continue
            
            try:
                dot_product = np.dot(pergunta_embedding, chunk_embedding)
                norm_pergunta = np.linalg.norm(pergunta_embedding)
                norm_chunk = np.linalg.norm(chunk_embedding)
                
                if norm_pergunta > 0 and norm_chunk > 0:
                    similaridade = dot_product / (norm_pergunta * norm_chunk)
                else:
                    similaridade = 0
            except Exception as e:
                logger.warning(f"Erro ao calcular similaridade: {e}")
                similaridade = 0
            
            resultados.append({
                "doc_id": data.get("doc_id"),
                "filename": data.get("filename"),
                "chunk_id": data.get("chunk_id"),
                "texto": data.get("texto"),
                "similaridade": float(similaridade),
                "type": data.get("type", "unknown")
            })
        
        resultados.sort(key=lambda x: x["similaridade"], reverse=True)
        top_chunks = resultados[:top_k]
        
        logger.info(f"MEMORIA RECUPERADA: {len(top_chunks)} chunks encontrados")
        
        return top_chunks
    
    except Exception as e:
        logger.error(f"Erro ao buscar chunks: {e}")
        return []

def deletar_documento_firestore(doc_id: str) -> bool:
    """Deleta um documento especifico do Firestore"""
    if firestore_client is None:
        logger.warning("Firestore nao disponivel")
        return False
    
    try:
        logger.info(f"Deletando documento: {doc_id}")
        
        docs = firestore_client.collection("documentos").where("doc_id", "==", doc_id).stream()
        
        deletados = 0
        for doc in docs:
            doc.reference.delete()
            deletados += 1
        
        logger.info(f"Documento deletado: {deletados} chunks removidos")
        metrics.record_document_delete()
        return True
    
    except Exception as e:
        logger.error(f"Erro ao deletar documento: {e}")
        return False

def limpar_memoria_completa():
    """Limpa TODA a memoria do Firestore"""
    if firestore_client is None:
        logger.warning("Firestore nao disponivel")
        return 0
    
    try:
        logger.info("LIMPANDO MEMORIA COMPLETA...")
        
        docs = firestore_client.collection("documentos").stream()
        deletados = 0
        
        for doc in docs:
            doc.reference.delete()
            deletados += 1
        
        logger.info(f"Memoria limpa: {deletados} chunks deletados")
        metrics.record_memory_clear()
        return deletados
    
    except Exception as e:
        logger.error(f"Erro ao limpar memoria: {e}")
        return 0

# ═══════════════════════════════════════════════════════════════════════════
# FUNCOES DE GERACAO COM MINICPM-2.5B QUANTIZADO (LOCAL)
# ═══════════════════════════════════════════════════════════════════════════

def gerar_resposta_com_contexto_local(
    pergunta: str,
    chunks_contexto: List[Dict],
    max_tokens: int = MAX_NEW_TOKENS,
    temperature: float = TEMPERATURE,
    top_p: float = TOP_P
) -> tuple:
    """Gera resposta usando RAG + SYSTEM PROMPT localmente"""
    try:
        logger.info(f"GERANDO RESPOSTA COM MEMORIA (via Modelo Local)...")
        logger.info(f"   Pergunta: {pergunta[:60]}...")
        logger.info(f"   Chunks de memoria: {len(chunks_contexto)}")
        
        if not model_loaded:
            logger.error("Modelo nao foi carregado")
            metrics.record_model_error()
            return None, False, []
        
        if chunks_contexto:
            contexto_texto = "\n\n".join([
                f"[FONTE: {c['filename']} - Secao {c['chunk_id']+1}]\n{c['texto']}"
                for c in chunks_contexto
            ])
        else:
            contexto_texto = "Nenhum documento disponivel na memoria para esta pergunta."
        
        prompt = f"""{SYSTEM_PROMPT}

CONTEXTO RECUPERADO DA MEMORIA:
{contexto_texto}

PERGUNTA DO USUARIO:
{pergunta}

RESPOSTA (Baseada EXCLUSIVAMENTE na memoria acima):"""
        
        logger.info(f"Prompt montado com {len(chunks_contexto)} fontes ({len(prompt)} caracteres)")
        logger.info(f"Gerando resposta com modelo local...")
        
        resposta = model_pipeline(
            prompt,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=True
        )
        
        if not resposta or len(resposta) == 0:
            logger.error("Resposta vazia do modelo")
            metrics.record_model_error()
            return None, False, []
        
        resposta_texto = resposta[0].get("generated_text", "")
        
        if not resposta_texto:
            logger.error("Resposta vazia do modelo")
            metrics.record_model_error()
            return None, False, []
        
        resposta_texto = resposta_texto.replace(prompt, "").strip()
        
        metrics.record_model_call()
        logger.info(f"Resposta gerada com sucesso ({len(resposta_texto)} caracteres)")
        
        fontes = list(set([f"{c['filename']} (Secao {c['chunk_id']+1})" for c in chunks_contexto]))
        
        return resposta_texto, True, fontes
    
    except Exception as e:
        metrics.record_model_error()
        logger.error(f"Erro ao gerar resposta: {e}")
        return None, False, []

def gerar_resposta_simples_local(
    pergunta: str,
    max_tokens: int = MAX_NEW_TOKENS,
    temperature: float = TEMPERATURE,
    top_p: float = TOP_P
) -> tuple:
    """Gera resposta simples com SYSTEM PROMPT localmente"""
    try:
        logger.info(f"GERANDO RESPOSTA COM SYSTEM PROMPT (via Modelo Local)...")
        
        if not model_loaded:
            logger.error("Modelo nao foi carregado")
            metrics.record_model_error()
            return None, False
        
        prompt = f"""{SYSTEM_PROMPT}

PERGUNTA DO USUARIO: {pergunta}

RESPOSTA:"""
        
        logger.info(f"Gerando resposta com modelo local...")
        
        resposta = model_pipeline(
            prompt,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=True
        )
        
        if not resposta or len(resposta) == 0:
            logger.error("Resposta vazia do modelo")
            metrics.record_model_error()
            return None, False
        
        resposta_texto = resposta[0].get("generated_text", "")
        
        if not resposta_texto:
            logger.error("Resposta vazia do modelo")
            metrics.record_model_error()
            return None, False
        
        resposta_texto = resposta_texto.replace(prompt, "").strip()
        
        metrics.record_model_call()
        logger.info(f"Resposta gerada com sucesso ({len(resposta_texto)} caracteres)")
        
        return resposta_texto, True
    
    except Exception as e:
        metrics.record_model_error()
        logger.error(f"Erro ao gerar resposta: {e}")
        return None, False

# ═══════════════════════════════════════════════════════════════════════════
#  LIFESPAN - INICIALIZACAO AUTOMATICA
# ═══════════════════════════════════════════════════════════════════════════

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Gerencia ciclo de vida da aplicacao"""
    logger.info("="*80)
    logger.info(" INICIALIZANDO - IA Document Assistant v4.5.0 (RENDER CLOUD)")
    logger.info("="*80)

    try:
        global embedding_model
        
        logger.info("\nINICIALIZANDO MODELOS E SERVICOS...\n")
        
        Path("./uploads").mkdir(exist_ok=True)
        Path("./temp").mkdir(exist_ok=True)
        logger.info("Diretorios criados")
        
        if carregar_modelo_local():
            logger.info("✓ Modelo Local MiniCPM-2.5B pronto")
        else:
            logger.error("✗ ERRO: Nao foi possivel carregar o modelo local")

        if inicializar_embeddings():
            logger.info("✓ Embeddings (Memorizacao Semantica) prontos")
        else:
            logger.warning("✗ Embeddings nao disponveis")

        if inicializar_firebase():
            logger.info("✓ Firebase + Firestore pronto")
        else:
            logger.warning("✗ Firebase nao disponvel (funcionar sem persistencia)")

        logger.info("\n" + "="*80)
        logger.info(" APLICACAO INICIADA COM SUCESSO!")
        logger.info("="*80)
        logger.info(f" Acesso em: http://{HOST}:{PORT}")
        logger.info(f" Documentacao: http://{HOST}:{PORT}/docs")
        if firestore_client:
            logger.info(" Sistema de Memoria: ATIVO (Firebase Firestore)")
        else:
            logger.info(" Sistema de Memoria: DESATIVADO (coloque firebase.json para ativar)")

        logger.info(f" Modelo: MiniCPM-2.5B Quantizado 4-bit (Cloud - Render)")
        logger.info(f" Device: {DEVICE}")
        logger.info(f" Cache: {MODEL_CACHE_DIR}")
        logger.info("="*80 + "\n")

    except Exception as e:
        logger.error(f" ERRO CRITICO: {e}")
        raise

    yield

    logger.info("\n" + "="*80)
    logger.info(" ENCERRANDO APLICACAO...")
    logger.info("="*80)
    try:
        if Path("./temp").exists():
            shutil.rmtree("./temp")
            logger.info("Arquivos temporarios deletados")
    except Exception as e:
        logger.warning(f"Erro ao limpar temporarios: {e}")
    
    logger.info("Aplicacao encerrada. Memoria preservada no Firebase.")
    logger.info("="*80 + "\n")


# ═══════════════════════════════════════════════════════════════════════════
# INICIALIZACAO DO FASTAPI
# ═══════════════════════════════════════════════════════════════════════════

app = FastAPI(
    title="IA Document Assistant v4.5.0",
    description="IA Treinada em Documentos com MiniCPM-2.5B Quantizado 4-bit (Cloud) + Firebase Firestore - Otimizado para Render",
    version="4.5.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path("./uploads")
TEMP_DIR = Path("./temp")

# ═════════════════════════════════════════════════════   ═════════════════════
# MODELOS PYDANTIC
# ═══════════════════════════════════════════════════════════════════════════

class ChatRequest(BaseModel):
    """Modelo de requisicao para o endpoint /chat"""
    texto: str = Field(..., min_length=1, max_length=2000)
    max_tokens: int = Field(128, ge=50, le=2048)
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    top_p: float = Field(0.9, ge=0.0, le=1.0)
    usar_rag: bool = Field(True)
    top_k: int = Field(5, ge=1, le=20)

class ChatResponse(BaseModel):
    """Modelo de resposta para o endpoint /chat"""
    resposta: str
    status: str
    tempo_processamento: float
    modelo_usado: str
    chunks_utilizados: int = 0
    fontes: List[str] = []
    memoria_consultada: bool = True

class UploadResponse(BaseModel):
    """Resposta do upload de documento"""
    status: str
    filename: str
    tamanho_bytes: int
    doc_id: str
    chunks_criados: int
    chunks_salvos_firestore: int
    tempo_processamento: float
    timestamp: str

class HealthResponse(BaseModel):
    """Resposta de health check"""
    status: str
    ambiente: str
    modelos_disponivel: Dict[str, bool]
    timestamp: str
    versao: str

class StatsResponse(BaseModel):
    """Resposta de estatisticas"""
    stats: Dict

# ═══════════════════════════════════════════════════════════════════════════
# ENDPOINTS DA API
# ═══════════════════════════════════════════════════════════════════════════

@app.get("/")
async def root():
    """Root endpoint - Status da API"""
    return {
        "status": "API Rodando!",
        "versao": "4.5.0",
        "ambiente": ENVIRONMENT,
        "ia": "MiniCPM-2.5B Quantizado 4-bit - Treinada em Documentos",
        "memoria": "Firebase Firestore (Persistente)" if firestore_client else "Cache Local",
        "firebase_conectado": firestore_client is not None,
        "model_loaded": model_loaded,
        "device": DEVICE,
        "cache_dir": MODEL_CACHE_DIR,
        "timestamp": datetime.now().isoformat(),
        "endpoints": {
            "upload": "POST /upload (treinar com documento)",
            "chat": "POST /chat (fazer pergunta)",
            "memory": "GET /memory (status da memoria)",
            "chunks": "GET /chunks (listar chunks)",
            "search": "GET /search (buscar por termo)",
            "document_info": "GET /document-info (info do documento)",
            "delete_document": "DELETE /delete-document (deletar documento)",
            "clear_memory": "DELETE /clear-memory (limpar toda memoria)",
            "health": "GET /health (status de saude)",
            "stats": "GET /stats (estatisticas)",
            "docs": "GET /docs (documentacao interativa)"
        }
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check da aplicacao"""
    return HealthResponse(
        status="online",
        ambiente=ENVIRONMENT,
        modelos_disponivel={
            "model_local": model_loaded,
            "embeddings": embedding_model is not None,
            "firebase": firestore_client is not None
        },
        timestamp=datetime.now().isoformat(),
        versao="4.5.0"
    )

@app.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """Upload e treinamento da IA com documentos"""
    inicio = time.time()
    doc_id = str(uuid.uuid4())
    
    try:
        logger.info("="*80)
        logger.info(f"NOVO TREINAMENTO: {file.filename}")
        logger.info("="*80)
        
        contents = await file.read()
        file_size = len(contents)
        
        validar_arquivo(file.filename, file_size)
        logger.info(f"Arquivo validado: {file_size / 1024:.1f} KB")
        
        file_path = TEMP_DIR / file.filename
        with open(file_path, "wb") as f:
            f.write(contents)
        logger.info(f"Arquivo salvo temporariamente")
        
        logger.info("\nETAPA 1: LEITURA DO DOCUMENTO...")
        texto = extrair_texto(str(file_path), file.filename)
        texto = limpar_texto(texto)
        logger.info(f"Documento lido: {len(texto)} caracteres")
        
        logger.info("\nETAPA 2: PROCESSAMENTO EM SEGMENTOS...")
        chunks = dividir_em_chunks(texto)
        
        logger.info("\nETAPA 3: ADICIONANDO A MEMORIA...")
        chunks_salvos = salvar_chunks_firestore(doc_id, file.filename, chunks)

        tempo_total = time.time() - inicio
        metrics.record_upload(len(texto), tempo_total)
        
        logger.info("\n" + "="*80)
        logger.info(f"IA TREINADA COM SUCESSO!")
        logger.info(f"    Documento: {file.filename}")
        logger.info(f"    ID: {doc_id}")
        logger.info(f"    Segmentos: {len(chunks)}")
        logger.info(f"    Salvos em Firestore: {chunks_salvos}")
        logger.info(f"    Tempo: {tempo_total:.2f}s")
        logger.info("="*80 + "\n")
        
        file_path.unlink()
        
        return UploadResponse(
            status="sucesso",
            filename=file.filename,
            tamanho_bytes=file_size,
            doc_id=doc_id,
            chunks_criados=len(chunks),
            chunks_salvos_firestore=chunks_salvos,
            tempo_processamento=tempo_total,
            timestamp=datetime.now().isoformat()
        )

    except Exception as e:
        metrics.record_error()
        logger.error(f"ERRO NO UPLOAD: {e}")
        logger.error("="*80 + "\n")
        raise HTTPException(status_code=500, detail=f"Erro: {str(e)}")

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Endpoint de chat - A IA responde usando sua memoria"""
    inicio = time.time()
    
    try:
        logger.info("="*80)
        logger.info(f"PERGUNTA PARA A IA")
        logger.info("="*80)
        logger.info(f"Pergunta: {request.texto[:80]}...")
        logger.info(f"Usar memoria (RAG): {request.usar_rag}")
        
        if not model_loaded:
            raise HTTPException(status_code=503, detail="Modelo nao foi carregado")
        
        chunks_utilizados = []
        fontes = []
        
        if request.usar_rag and firestore_client is not None:
            logger.info(f"\nCONSULTANDO MEMORIA...")
            chunks_utilizados = buscar_chunks_relevantes(request.texto, top_k=request.top_k)
            logger.info(f"{len(chunks_utilizados)} documentos recuperados")
            
            logger.info(f"\nPENSANDO E RESPONDENDO (COM CONTEXTO)...")
            resposta, sucesso, fontes = gerar_resposta_com_contexto_local(
                request.texto,
                chunks_utilizados,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                top_p=request.top_p
            )
        else:
            logger.info(f"\nRESPONDENDO COM SYSTEM PROMPT...")
            resposta, sucesso = gerar_resposta_simples_local(
                request.texto,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                top_p=request.top_p
            )
        
        if not sucesso:
            raise HTTPException(status_code=500, detail="Erro ao gerar resposta")
        
        tempo_total = time.time() - inicio
        metrics.record_chat()
        
        logger.info("\n" + "="*80)
        logger.info(f"RESPOSTA GERADA!")
        logger.info(f"    Documentos consultados: {len(chunks_utilizados)}")
        logger.info(f"    Tempo: {tempo_total:.2f}s")
        logger.info("="*80 + "\n")
        
        return ChatResponse(
            resposta=resposta,
            status="sucesso",
            tempo_processamento=round(tempo_total, 2),
            modelo_usado="MiniCPM-2.5B Quantizado 4-bit (Cloud - Render)",
            chunks_utilizados=len(chunks_utilizados),
            fontes=fontes,
            memoria_consultada=True
        )

    except Exception as e:
        metrics.record_error()
        logger.error(f"ERRO: {e}")
        logger.error("="*80 + "\n")
        raise HTTPException(status_code=500, detail=f"Erro: {str(e)}")

@app.get("/memory")
async def get_memory_status():
    """Status da memoria da IA"""
    try:
        if firestore_client is None:
            return {
                "status": "SEM FIREBASE",
                "documentos_treinados": 0,
                "total_chunks": 0,
                "mensagem": "Configure firebase.json para ativar o Firestore",
                "timestamp": datetime.now().isoformat()
            }
        
        docs = firestore_client.collection("documentos").stream()
        doc_ids = set()
        files = {}
        total = 0
        
        for doc in docs:
            total += 1
            data = doc.to_dict()
            doc_ids.add(data.get("doc_id"))
            filename = data.get("filename", "unknown")
            files[filename] = files.get(filename, 0) + 1

        return {
            "status": "MEMORIA ATIVA",
            "documentos_treinados": len(doc_ids),
            "total_chunks": total,
            "documentos": [{"filename": k, "chunks": v} for k, v in files.items()],
            "timestamp": datetime.now().isoformat()
        }

    except Exception as e:
        logger.error(f"Erro ao acessar memoria: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/chunks")
async def listar_chunks(doc_id: Optional[str] = None, limit: int = 10):
    """Lista chunks na memoria"""
    try:
        if firestore_client is None:
            return {
                "status": "SEM FIREBASE",
                "total_chunks": 0,
                "chunks": [],
                "timestamp": datetime.now().isoformat()
            }
        
        docs = firestore_client.collection("documentos").stream()
        chunks = []
        
        for doc in docs:
            data = doc.to_dict()
            if doc_id is None or data.get("doc_id") == doc_id:
                chunks.append({
                    "doc_id": data.get("doc_id"),
                    "chunk_id": data.get("chunk_id"),
                    "texto_preview": data.get("texto", "")[:200]
                })
        
        return {
            "status": "sucesso",
            "total_chunks": len(chunks),
            "chunks": chunks[:limit],
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Erro ao listar chunks: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/search")
async def search_chunks(q: str = Query(..., min_length=1), limit: int = 10):
    """Buscar chunks por termo"""
    try:
        if firestore_client is None:
            raise HTTPException(status_code=503, detail="Firestore nao disponivel")
        
        chunks_semanticos = buscar_chunks_relevantes(q, top_k=min(limit, TOP_K_MAX))
        
        docs = firestore_client.collection("documentos").stream()
        chunks_keyword = []
        
        for doc in docs:
            data = doc.to_dict()
            texto = data.get("texto", "").lower()
            
            if q.lower() in texto:
                chunks_keyword.append({
                    "doc_id": data.get("doc_id"),
                    "filename": data.get("filename"),
                    "chunk_id": data.get("chunk_id"),
                    "texto": data.get("texto", "")[:200],
                    "tipo": "keyword"
                })
        
        return {
            "status": "sucesso",
            "termo_busca": q,
            "resultados_semanticos": len(chunks_semanticos),
            "resultados_keyword": len(chunks_keyword),
            "chunks_semanticos": chunks_semanticos[:limit],
            "chunks_keyword": chunks_keyword[:limit],
            "timestamp": datetime.now().isoformat()
        }
    
    except Exception as e:
        logger.error(f"Erro na busca: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/document-info")
async def get_document_info(doc_id: str = Query(...)):
    """Informacoes detalhadas de um documento"""
    try:
        if firestore_client is None:
            raise HTTPException(status_code=503, detail="Firestore nao disponivel")
        
        docs = firestore_client.collection("documentos").where("doc_id", "==", doc_id).stream()
        
        chunks = []
        filename = None
        doc_type = None
        created_at = None
        
        for doc in docs:
            data = doc.to_dict()
            chunks.append({
                "chunk_id": data.get("chunk_id"),
                "texto": data.get("texto", "")[:150],
                "tamanho": len(data.get("texto", ""))
            })
            filename = data.get("filename")
            doc_type = data.get("type")
            created_at = data.get("created_at")
        
        if not chunks:
            raise HTTPException(status_code=404, detail="Documento nao encontrado")
        
        return {
            "status": "sucesso",
            "doc_id": doc_id,
            "filename": filename,
            "tipo": doc_type,
            "total_chunks": len(chunks),
            "tamanho_total": sum(c["tamanho"] for c in chunks),
            "criado_em": created_at,
            "chunks": chunks,
            "timestamp": datetime.now().isoformat()
        }
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Erro: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/delete-document")
async def delete_document(doc_id: str = Query(...)):
    """Deletar um documento especifico da memoria"""
    try:
        if firestore_client is None:
            raise HTTPException(status_code=503, detail="Firestore nao disponivel")
        
        sucesso = deletar_documento_firestore(doc_id)
        
        if not sucesso:
            raise HTTPException(status_code=404, detail="Documento nao encontrado")
        
        return {
            "status": "sucesso",
            "message": f"Documento {doc_id} deletado com sucesso",
            "timestamp": datetime.now().isoformat()
        }
    
    except Exception as e:
        logger.error(f"Erro ao deletar: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/clear-memory")
async def clear_memory():
    """Limpar TODA a memoria da IA"""
    try:
        if firestore_client is None:
            raise HTTPException(status_code=503, detail="Firestore nao disponivel")
        
        deletados = limpar_memoria_completa()
        
        return {
            "status": "sucesso",
            "message": f"Memoria limpa: {deletados} chunks deletados",
            "warning": "ACAO IRREVERSIVEL",
            "timestamp": datetime.now().isoformat()
        }
    
    except Exception as e:
        logger.error(f"Erro ao limpar memoria: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/stats", response_model=StatsResponse)
async def get_stats():
    """Estatisticas da IA em tempo real"""
    logger.info("Solicitacao de estatisticas...")
    stats = metrics.get_stats()
    stats["timestamp"] = datetime.now().isoformat()
    stats["message"] = "IA Operacional - Sistema em Execucao"
    return StatsResponse(stats=stats)

# ═══════════════════════════════════════════════════════════════════════════
#  PONTO DE EXECUCAO
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import uvicorn
    
    logger.info(" Iniciando servidor Uvicorn...")
    uvicorn.run(
        "main:app",
        host=HOST,
        port=PORT,
        log_level=LOG_LEVEL.lower(),
        access_log=True,
        reload=DEBUG
    )
