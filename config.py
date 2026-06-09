# ═══════════════════════════════════════════════════════════════════════════
# ⚙️ APPLICATION CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════

import os
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

# Carrega variáveis de ambiente do arquivo .env
load_dotenv()

# ═══════════════════════════════════════════════════════════════════════════
# 🌍 ENVIRONMENT
# ═══════════════════════════════════════════════════════════════════════════

class EnvironmentConfig:
    """Configurações de ambiente"""
    ENVIRONMENT = os.getenv("ENVIRONMENT", "local").lower()
    DEBUG = os.getenv("DEBUG", "false").lower() == "true"
    
    @classmethod
    def is_cloud(cls) -> bool:
        """Verifica se está em ambiente cloud"""
        return cls.ENVIRONMENT == "cloud"
    
    @classmethod
    def is_local(cls) -> bool:
        """Verifica se está em ambiente local"""
        return cls.ENVIRONMENT == "local"
    
    @classmethod
    def is_production(cls) -> bool:
        """Verifica se está em produção"""
        return cls.ENVIRONMENT in ["cloud", "production"]


# ═══════════════════════════════════════════════════════════════════════════
# 🤖 MODEL CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════

class ModelConfig:
    """Configurações do modelo"""
    GPT4ALL_MODEL = os.getenv("GPT4ALL_MODEL", "./models/Mistral-7B-OpenOrca-Q4_K_M.gguf")
    MODEL_PATH = os.getenv("MODEL_PATH", "./models")
    HUGGINGFACE_MODEL_ID = "munish0838/Mistral-7B-OpenOrca-Q4_K_M-GGUF"
    HUGGINGFACE_MODEL_FILE = "Mistral-7B-OpenOrca-Q4_K_M.gguf"
    
    @classmethod
    def get_model_path(cls) -> str:
        """Retorna o caminho do modelo com base no ambiente"""
        if EnvironmentConfig.is_cloud():
            return os.path.join(cls.MODEL_PATH, cls.HUGGINGFACE_MODEL_FILE)
        else:
            return cls.GPT4ALL_MODEL


# ═══════════════════════════════════════════════════════════════════════════
# 🔑 FIREBASE CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════

class FirebaseConfig:
    """Configurações do Firebase"""
    FIREBASE_CREDS = os.getenv("FIREBASE_CREDS", "./firebase.json")
    
    @classmethod
    def is_enabled(cls) -> bool:
        """Verifica se Firebase está habilitado"""
        return os.path.exists(cls.FIREBASE_CREDS)


# ═══════════════════════════════════════════════════════════════════════════
# 📁 UPLOAD CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════

class UploadConfig:
    """Configurações de upload"""
    MAX_FILE_SIZE = int(os.getenv("MAX_FILE_SIZE", 52428800))  # 50MB
    ALLOWED_EXTENSIONS = set(
        ext.strip() 
        for ext in os.getenv("ALLOWED_EXTENSIONS", ".pdf,.png,.jpg,.jpeg,.bmp,.tiff,.gif,.txt").split(",")
    )
    UPLOAD_DIR = Path("./uploads")
    TEMP_DIR = Path("./temp")
    
    @classmethod
    def create_directories(cls):
        """Cria diretórios necessários"""
        cls.UPLOAD_DIR.mkdir(exist_ok=True)
        cls.TEMP_DIR.mkdir(exist_ok=True)
    
    @classmethod
    def is_allowed_extension(cls, filename: str) -> bool:
        """Verifica se extensão é permitida"""
        ext = Path(filename).suffix.lower()
        return ext in cls.ALLOWED_EXTENSIONS


# ════════════════════  ══════════════════════════════════════════════════════
# 🔍 DOCUMENT PROCESSING CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════

class ProcessingConfig:
    """Configurações de processamento de documentos"""
    CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 500))
    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 100))
    TOP_K_DEFAULT = int(os.getenv("TOP_K_DEFAULT", 5))


# ═══════════════════════════════════════════════════════════════════════════
# 🔤 OCR CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════

class OCRConfig:
    """Configurações de OCR"""
    TESSERACT_PATH = os.getenv("TESSERACT_PATH", r"C:\Program Files\Tesseract-OCR\tesseract.exe")
    USE_GPU = os.getenv("USE_GPU", "false").lower() == "true"


# ═══════════════════════════════════════════════════════════════════════════
# 🌐 EXTERNAL API CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════

class ExternalAPIConfig:
    """Configurações de APIs externas"""
    EXTERNAL_API_URL = os.getenv("EXTERNAL_API_URL", "https://api.example.com/search")
    WIKIPEDIA_API = os.getenv("WIKIPEDIA_API", "https://en.wikipedia.org/w/api.php")


# ═══════════════════════════════════════════════════════════════════════════
# 🖥️ SERVER CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════

class ServerConfig:
    """Configurações do servidor"""
    HOST = os.getenv("HOST", "0.0.0.0")
    PORT = int(os.getenv("PORT", 8000))
    API_HOST = os.getenv("API_HOST", "0.0.0.0")
    API_PORT = int(os.getenv("API_PORT", 8000))
    LOG_LEVEL = os.getenv("LOG_LEVEL", "info").lower()
    
    @classmethod
    def get_url(cls) -> str:
        """Retorna URL base do servidor"""
        protocol = "https" if not cls.HOST == "127.0.0.1" else "http"
        return f"{protocol}://{cls.HOST}:{cls.PORT}"


# ═══════════════════════════════════════════════════════════════════════════
# 📊 APPLICATION CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════

class AppConfig:
    """Configurações da aplicação"""
    APP_NAME = os.getenv("APP_NAME", "IA Document Assistant")
    APP_VERSION = os.getenv("APP_VERSION", "4.0.0")
    DEBUG = os.getenv("DEBUG", "false").lower() == "true"


# ═══════════════════════════════════════════════════════════════════════════
# 🔐 SECURITY CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════

class SecurityConfig:
    """Configurações de segurança"""
    SECRET_KEY = os.getenv("SECRET_KEY", "change-me-in-production")
    API_KEY = os.getenv("API_KEY", "")
    
    @classmethod
    def validate_production(cls):
        """Valida configurações de produção"""
        if EnvironmentConfig.is_production():
            if cls.SECRET_KEY == "change-me-in-production":
                raise ValueError("❌ SECRET_KEY deve ser alterada em produção!")


# ═══════════════════════════════════════════════════════════════════════════
# 🌐 CORS CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════

class CORSConfig:
    """Configurações de CORS"""
    CORS_ORIGINS = os.getenv("CORS_ORIGINS", "*").split(",")
    
    @classmethod
    def get_origins(cls) -> list:
        """Retorna lista de origins permitidos"""
        return [origin.strip() for origin in cls.CORS_ORIGINS if origin.strip()]


# ═══════════════════════════════════════════════════════════════════════════
# 💾 CACHE CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════

class CacheConfig:
    """Configurações de cache"""
    CACHE_SIZE = int(os.getenv("CACHE_SIZE", 1000))
    CACHE_TTL = int(os.getenv("CACHE_TTL", 3600))


# ═══════════════════════════════════════════════════════════════════════════
# 📝 LOGGING CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════

class LoggingConfig:
    """Configurações de logging"""
    LOG_FILE = os.getenv("LOG_FILE", "app.log")
    LOG_FILE_MAX_SIZE = int(os.getenv("LOG_FILE_MAX_SIZE", 10485760))  # 10MB
    LOG_BACKUP_COUNT = int(os.getenv("LOG_BACKUP_COUNT", 5))


# ═══════════════════════════════════════════════════════════════════════════
# 🎯 CONFIGURATION AGGREGATOR
# ═══════════════════════════════════════════════════════════════════════════

class Config:
    """Configuração centralizada"""
    # Environment
    environment = EnvironmentConfig()
    
    # Models
    model = ModelConfig()
    
    # Firebase
    firebase = FirebaseConfig()
    
    # Upload
    upload = UploadConfig()
    
    # Processing
    processing = ProcessingConfig()
    
    # OCR
    ocr = OCRConfig()
    
    # External APIs
    external_api = ExternalAPIConfig()
    
    # Server
    server = ServerConfig()
    
    # Application
    app = AppConfig()
    
    # Security
    security = SecurityConfig()
    
    # CORS
    cors = CORSConfig()
    
    # Cache
    cache = CacheConfig()
    
    # Logging
    logging = LoggingConfig()
    
    @classmethod
    def init(cls):
        """Inicializa configurações na startup"""
        # Criar diretórios
        cls.upload.create_directories()
        
        # Validar produção
        if cls.environment.is_production():
            cls.security.validate_production()
        
        # Log configurações iniciais
        print(f"🌍 Ambiente: {cls.environment.ENVIRONMENT}")
        print(f"🤖 Modelo: {cls.model.get_model_path()}")
        print(f"🖥️ Servidor: {cls.server.HOST}:{cls.server.PORT}")
        print(f"📊 Debug: {cls.app.DEBUG}")


# Inicialização automática
if __name__ == "__main__":
    Config.init()