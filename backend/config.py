"""
配置文件
存儲模型路徑、API 設置等配置
"""
import os
from pathlib import Path

# 項目根目錄
PROJECT_ROOT = Path(__file__).parent.parent

# 模型路徑配置
MODEL_PATHS = {
    # Text AIGC Model (RoBERTa)
    'text_aigc': {
        'path': os.path.join(PROJECT_ROOT, 'text_aigc/model/roberta-fake-news-detection-final'),
        'enabled': False  # 暫時禁用，模型路徑需要確認
    },
    
    # Text Intent Model (CB-LLM)
    'text_intent': {
        'path': os.path.join(PROJECT_ROOT, 'text_intent/checkpoints/final'),
        'enabled': False  # 暫時禁用，需要實際實作
    },
    
    # Image AIGC Model (CBM)
    'image_aigc': {
        'encoder_path': os.path.join(PROJECT_ROOT, 'checkpoints/image/cbm-encoder.pt'),
        'predictor_path': os.path.join(PROJECT_ROOT, 'checkpoints/image/cbm-predictor.pt'),
        'threshold': 0.45,
        'enabled': True
    }
}

# 決策層配置
FUSION_CONFIG = {
    'method': 'linear',  # 'linear', 'max', 'min', 'avg', 'voting'
    'weights': {
        'text_aigc': 0.4,
        'text_intent': 0.3,
        'image_aigc': 0.3
    },
    'threshold': 0.5
}

# API 服務器配置
API_CONFIG = {
    'host': '0.0.0.0',
    'port': 5000,
    'debug': False,
    'cors_origins': '*',  # 允許所有跨域請求
    'max_content_length': 16 * 1024 * 1024  # 16MB 最大上傳大小
}

# 日誌配置
LOGGING_CONFIG = {
    'level': 'INFO',
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'log_file': os.path.join(PROJECT_ROOT, 'backend/logs/api.log')
}

# 爬蟲配置
CRAWLER_CONFIG = {
    'timeout': 30,
    'max_retries': 3,
    'user_agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
    'max_images_per_article': 5
}

# Google Custom Search API (用於爬蟲)
GOOGLE_API_CONFIG = {
    'api_key': 'AIzaSyDkSZuWM1STmwUuj0ko7XZQXah3VlJtSRQ',
    'cx': '26c69c2c319fb4ea4'
}
