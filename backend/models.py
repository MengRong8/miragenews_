"""
模型推理模組
整合三個模型: Text AIGC (RoBERTa), Text Intent (CB-LLM), Image AIGC (CBM)
"""
__all__ = ['TextAIGCModel', 'TextIntentModel', 'ImageAIGCModel', 'ModelInference']

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from typing import Dict, Optional, Tuple, List
from PIL import Image
import torchvision.transforms as transforms
import logging
import sys
import os
from pathlib import Path
import base64
import io
import requests
from urllib.parse import urlsplit, urlunsplit
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 添加項目根目錄到 path
sys.path.insert(0, str(Path(__file__).parent.parent))

# 嘗試導入 CBM 模型類
try:
    from img_cbm.models.mirage_img import ObjectClassCBMEncoder, ObjectClassCBMPredictor
    CBM_AVAILABLE = True
except ImportError as e:
    logger.warning(f"無法導入 CBM 模型: {e}")
    CBM_AVAILABLE = False
    ObjectClassCBMEncoder = None
    ObjectClassCBMPredictor = None

# 嘗試導入 BLIP2（用於 CBM 特徵提取）
try:
    from transformers import Blip2Processor, Blip2ForConditionalGeneration
    BLIP2_AVAILABLE = True
except ImportError:
    logger.warning("無法導入 BLIP2，Image AIGC 模型將無法使用")
    BLIP2_AVAILABLE = False
    Blip2Processor = None
    Blip2ForConditionalGeneration = None

# 嘗試導入 Unsloth（用於 Text Intent CB-LLM）
try:
    from unsloth import FastLanguageModel
    UNSLOTH_AVAILABLE = True
except ImportError:
    logger.warning("無法導入 Unsloth，Text Intent 模型將無法使用")
    UNSLOTH_AVAILABLE = False
    FastLanguageModel = None


DEFAULT_CBM_CONCEPT_MAP = [
    "情緒化",
    "new_誇大與聳動",
    "new_煽動性",
    "不實",
    "new_主觀",
    "極端",
    "威脅性",
    "虛假引用",
    "new_偏頗",
    "標題黨",
    "譁眾取寵",
    "斷章取義",
    "情緒操控",
    "權威訴求",
    "假兩難",
]


def _load_intent_concept_map() -> List[str]:
    concept_map_path = os.getenv("TEXT_INTENT_CONCEPT_MAP_PATH", "").strip()
    if concept_map_path and os.path.exists(concept_map_path):
        try:
            with open(concept_map_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            if isinstance(payload, list) and payload:
                return [str(x) for x in payload]
        except Exception as e:
            logger.warning(f"Failed to load TEXT_INTENT_CONCEPT_MAP_PATH: {e}")
    return list(DEFAULT_CBM_CONCEPT_MAP)


class NewsCBM(torch.nn.Module):
    """與 cb_llm_induction/eval.py 一致的 CBM head 封裝。"""

    def __init__(self, backbone, num_concepts: int = 15):
        super().__init__()
        self.backbone = backbone
        self.config = backbone.config
        self.concept_head = torch.nn.Linear(backbone.config.hidden_size, num_concepts)
        self.final_head = torch.nn.Linear(num_concepts, 1)

    def forward(self, input_ids, attention_mask=None):
        outputs = self.backbone.model.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        last_hidden_state = outputs.last_hidden_state[:, -1, :]

        concept_logits = self.concept_head(last_hidden_state)
        concept_logits = torch.clamp(concept_logits, min=-15, max=15)
        concept_probs = torch.sigmoid(concept_logits)
        final_logits = self.final_head(concept_probs)
        return concept_logits, final_logits


class TextAIGCModel:
    """
    Text AIGC Detection Model (RoBERTa)
    用於檢測文本是否為 AI 生成
    """
    
    def __init__(self, model_path: str = "web_crawling/model/roberta-fake-news-detection-final"):
        """
        Args:
            model_path: RoBERTa 模型路徑
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Loading Text AIGC Model on {self.device}...")
        
        # 獲取絕對路徑
        if not os.path.isabs(model_path):
            model_path = os.path.join(Path(__file__).parent.parent, model_path)
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                local_files_only=True
            )
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_path,
                local_files_only=True
            )
            self.model.to(self.device)
            self.model.eval()
            logger.info("Text AIGC Model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load Text AIGC Model: {e}")
            raise
    
    def predict(self, text: str) -> Dict:
        """
        預測文本是否為 AI 生成
        
        Args:
            text: 新聞文本內容
            
        Returns:
            {
                'score': float (0-1, 0=real, 1=fake/AIGC),
                'confidence': float,
                'label': str,
                'probabilities': dict
            }
        """
        try:
            # Tokenize
            inputs = self.tokenizer(
                text,
                truncation=True,
                padding=True,
                max_length=512,
                return_tensors="pt"
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Inference
            with torch.no_grad():
                outputs = self.model(**inputs)
                probs = F.softmax(outputs.logits, dim=-1)[0]
            
            # 提取結果
            fake_prob = probs[1].item()  # index 1 = FAKE/AIGC
            real_prob = probs[0].item()  # index 0 = REAL
            
            result = {
                'score': fake_prob,  # 0=real, 1=fake
                'confidence': max(fake_prob, real_prob),
                'label': 'AIGC' if fake_prob > 0.5 else 'Human-written',
                'probabilities': {
                    'real': real_prob,
                    'aigc': fake_prob
                }
            }
            
            return result
            
        except Exception as e:
            logger.error(f"Text AIGC prediction error: {e}")
            raise


class TextIntentModel:
    """
    Text Intent Detection Model (CB-LLM based on Qwen-3)
    用於檢測文本是否有誘導性（煽動性、情緒化等）
    """
    
    def __init__(self, model_path: str = "cb_llm_induction/cbm_checkpoints_V4/cbm_epoch_4.pth"):
        """
        Args:
            model_path: CB-LLM 模型路徑（包含 LoRA adapters）
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Loading Text Intent Model on {self.device}...")
        
        # 獲取絕對路徑
        if not os.path.isabs(model_path):
            model_path = os.path.join(Path(__file__).parent.parent, model_path)
        
        self.model_name = os.getenv("CBLLM_BASE_MODEL", "unsloth/Qwen3-8B")
        self.max_seq_length = int(os.getenv("CBLLM_MAX_SEQ_LENGTH", "1536"))
        self.load_in_4bit = os.getenv("CBLLM_LOAD_IN_4BIT", "true").lower() == "true"
        self.threshold = float(os.getenv("CBLLM_THRESHOLD", "0.5"))
        self.top_k = int(os.getenv("CBLLM_TOP_K", "3"))
        self.concept_names = _load_intent_concept_map()
        self.tokenizer = None
        self.model = None
        self.loaded = False

        if not UNSLOTH_AVAILABLE:
            logger.warning("Text Intent Model disabled because Unsloth is unavailable")
            return

        try:
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"CB-LLM checkpoint not found: {model_path}")

            # 1) 載入 Qwen backbone（與 eval.py 一致）
            backbone, tokenizer = FastLanguageModel.from_pretrained(
                model_name=self.model_name,
                max_seq_length=self.max_seq_length,
                dtype=torch.bfloat16,
                load_in_4bit=self.load_in_4bit,
            )

            tokenizer.padding_side = "left"
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token

            # 2) 掛載 LoRA adapter 結構（與 eval.py 一致）
            backbone = FastLanguageModel.get_peft_model(
                backbone,
                r=32,
                target_modules=[
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                ],
                lora_alpha=16,
                lora_dropout=0,
                bias="none",
                use_gradient_checkpointing="unsloth",
                random_state=3407,
                use_rslora=False,
                loftq_config=None,
            )

            # 3) 從 checkpoint 推回概念維度
            payload = torch.load(model_path, map_location="cpu")
            if isinstance(payload, dict) and "model_state" in payload:
                state_dict = payload["model_state"]
            elif isinstance(payload, dict):
                state_dict = payload
            else:
                raise ValueError("Unsupported CB-LLM checkpoint payload format")

            concept_weight = state_dict.get("concept_head.weight")
            num_concepts = int(concept_weight.shape[0]) if concept_weight is not None else len(self.concept_names)

            # 若概念數與預設名稱不符，按 eval.py 邏輯對齊
            if num_concepts > len(self.concept_names):
                extra = num_concepts - len(self.concept_names)
                self.concept_names.extend([f"ckpt_extra_concept_{i+1}" for i in range(extra)])
            elif num_concepts < len(self.concept_names):
                self.concept_names = self.concept_names[:num_concepts]

            # 4) 建立 CBM 並載入 checkpoint 權重
            cbm_model = NewsCBM(backbone, num_concepts=num_concepts).to(self.device)
            if self.device.type == "cuda":
                cbm_model = cbm_model.to(torch.bfloat16)

            missing, unexpected = cbm_model.load_state_dict(state_dict, strict=False)
            if missing or unexpected:
                logger.warning(
                    "Text Intent checkpoint non-strict load: missing=%d, unexpected=%d",
                    len(missing),
                    len(unexpected),
                )

            cbm_model.eval()
            self.model = cbm_model
            self.tokenizer = tokenizer
            self.loaded = True
            logger.info(
                "Text Intent Model loaded successfully (concepts=%d, threshold=%.2f)",
                len(self.concept_names),
                self.threshold,
            )

        except Exception as e:
            logger.error(f"Failed to load Text Intent Model: {e}")
            self.model = None
            self.loaded = False
    
    def predict(self, text: str) -> Dict:
        """
        預測文本是否有誘導性
        
        Args:
            text: 新聞文本內容
            
        Returns:
            {
                'score': float (0-1, 0=neutral, 1=manipulative),
                'confidence': float,
                'label': str,
                'detected_patterns': list
            }
        """
        if not self.loaded:
            logger.warning("Text Intent Model not loaded, returning dummy prediction")
            return {
                'score': 0.3,  # 佔位符分數
                'confidence': 0.6,
                'label': 'Neutral',
                'detected_patterns': []
            }

        try:
            inputs = self.tokenizer(
                text,
                truncation=True,
                padding=True,
                max_length=self.max_seq_length,
                return_tensors="pt",
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                c_logits, f_logits = self.model(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs.get("attention_mask"),
                )

                concept_probs = torch.sigmoid(c_logits.float())[0]  # [num_concepts]
                fake_prob = torch.sigmoid(f_logits.float().squeeze(-1))[0].item()

            concept_scores = concept_probs.cpu().tolist()
            top_k = min(self.top_k, len(concept_scores))
            top_indices = np.argsort(-np.asarray(concept_scores))[:top_k]

            top_concepts = [
                {
                    'rank': i + 1,
                    'index': int(idx),
                    'name': self.concept_names[int(idx)],
                    'score': float(concept_scores[int(idx)]),
                }
                for i, idx in enumerate(top_indices)
            ]

            return {
                'score': float(fake_prob),
                'confidence': float(abs(fake_prob - 0.5) * 2),
                'label': 'Manipulative' if fake_prob > self.threshold else 'Neutral',
                'detected_patterns': [x['name'] for x in top_concepts],
                'threshold': float(self.threshold),
                'cbllm_fake_prob': float(fake_prob),
                'cbllm_concept_probs': [float(v) for v in concept_scores],
                'top_concepts': top_concepts,
            }

        except Exception as e:
            logger.error(f"Text Intent prediction error: {e}")
            raise


class ImageAIGCModel:
    """
    Image AIGC Detection Model (CBM - Concept Bottleneck Model)
    用於檢測圖片是否為 AI 生成
    """
    
    def __init__(
        self,
        encoder_path: str = "checkpoints/image/cbm-encoder.pt",
        predictor_path: str = "checkpoints/image/cbm-predictor.pt",
        threshold: float = 0.45
    ):
        """
        Args:
            encoder_path: CBM encoder checkpoint 路徑
            predictor_path: CBM predictor checkpoint 路徑
            threshold: 判定閾值
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Loading Image AIGC Model (CBM) on {self.device}...")
        
        # 獲取絕對路徑
        if not os.path.isabs(encoder_path):
            encoder_path = os.path.join(Path(__file__).parent.parent, encoder_path)
        if not os.path.isabs(predictor_path):
            predictor_path = os.path.join(Path(__file__).parent.parent, predictor_path)
        
        self.threshold = threshold
        self.loaded = False

        # Default placeholders for safer failure handling
        self.encoder = None
        self.predictor = None
        self.blip2_processor = None
        self.blip2_vision_model = None
        self.class_names = []

        def _extract_state_dict(ckpt):
            if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
                return ckpt['model_state_dict']
            return ckpt

        def _remap_encoder_keys_for_sequential(state_dict):
            """classifiers.{i}.weight -> classifiers.{i}.0.weight"""
            remapped = {}
            for key, value in state_dict.items():
                if key.startswith('classifiers.') and key.count('.') == 2:
                    parts = key.split('.')
                    cls_idx, leaf = parts[1], parts[2]
                    remapped[f'classifiers.{cls_idx}.0.{leaf}'] = value
                else:
                    remapped[key] = value
            return remapped

        def _remap_encoder_keys_for_linear(state_dict):
            """classifiers.{i}.0.weight -> classifiers.{i}.weight"""
            remapped = {}
            for key, value in state_dict.items():
                if key.startswith('classifiers.') and '.0.' in key:
                    remapped[key.replace('.0.', '.')] = value
                else:
                    remapped[key] = value
            return remapped
        
        try:
            # 檢查依賴是否可用
            if not CBM_AVAILABLE:
                raise ImportError("CBM model classes not available")
            if not BLIP2_AVAILABLE:
                raise ImportError("BLIP2 not available")
            
            # 加載 CBM encoder (使用 weights_only=False 因為是信任的本地檔案)
            encoder_ckpt = torch.load(encoder_path, map_location=self.device, weights_only=False)
            
            # 建立 encoder 模型結構
            if ObjectClassCBMEncoder is None:
                raise ImportError("CBM model classes not available")
            
            self.encoder = ObjectClassCBMEncoder()
            encoder_state_dict = _extract_state_dict(encoder_ckpt)
            try:
                self.encoder.load_state_dict(encoder_state_dict)
            except RuntimeError:
                # Try both historical key layouts used by previous training scripts.
                try:
                    self.encoder.load_state_dict(_remap_encoder_keys_for_linear(encoder_state_dict))
                except RuntimeError:
                    self.encoder.load_state_dict(_remap_encoder_keys_for_sequential(encoder_state_dict))
            self.encoder.to(self.device)
            self.encoder.eval()
            
            # 載入 CBM predictor
            predictor_ckpt = torch.load(predictor_path, map_location=self.device, weights_only=False)
            
            self.predictor = ObjectClassCBMPredictor()
            predictor_state_dict = _extract_state_dict(predictor_ckpt)
            self.predictor.load_state_dict(predictor_state_dict)
            self.predictor.to(self.device)
            self.predictor.eval()
            
            # 載入 BLIP2 特徵提取器
            logger.info("Loading BLIP2 feature extractor...")
            # Use slow tokenizer to avoid tokenizer.json compatibility issues in some container environments.
            self.blip2_processor = Blip2Processor.from_pretrained(
                "Salesforce/blip2-flan-t5-xl",
                use_fast=False,
            )
            # Load the original BLIP2 checkpoint and extract the vision model so
            # features match the training-time encoder pipeline.
            blip2_full_model = Blip2ForConditionalGeneration.from_pretrained(
                "Salesforce/blip2-flan-t5-xl",
                torch_dtype=torch.float32,
                low_cpu_mem_usage=True,
            )
            self.blip2_vision_model = blip2_full_model.vision_model.to(self.device)
            self.blip2_vision_model.eval()
            del blip2_full_model
            
            # 載入 300 個 class names
            class_names_path = os.path.join(Path(__file__).parent.parent, "data/class_names.txt")
            if os.path.exists(class_names_path):
                with open(class_names_path, 'r') as f:
                    self.class_names = [line.strip() for line in f if line.strip()]
                logger.info(f"Loaded {len(self.class_names)} class names")
            else:
                logger.warning(f"class_names.txt not found at {class_names_path}")
                self.class_names = [f"concept_{i}" for i in range(300)]
            
            self.loaded = True
            logger.info(f"Image AIGC Model (CBM) loaded successfully (threshold={threshold})")
            
        except Exception as e:
            logger.error(f"Failed to load Image AIGC Model: {e}")
            self.loaded = False
            self.encoder = None
            self.predictor = None
            self.blip2_processor = None
            self.blip2_vision_model = None
    
    def _load_image_from_base64(self, base64_str: str) -> Image.Image:
        """從 Base64 字符串加載圖片"""
        # 移除 data URI prefix (如 data:image/jpeg;base64,)
        if ',' in base64_str:
            base64_str = base64_str.split(',')[1]
        
        image_data = base64.b64decode(base64_str)
        image = Image.open(io.BytesIO(image_data)).convert('RGB')
        return image
    
    def _load_image_from_url(self, url: str) -> Image.Image:
        """從 URL 加載圖片"""
        split = urlsplit(url)
        origin = f"{split.scheme}://{split.netloc}/" if split.scheme and split.netloc else ""

        candidate_urls = [url]
        # 有些站台會對含 query 的縮圖 URL 回傳 403，嘗試去掉 query 再抓一次。
        if split.query:
            stripped = urlunsplit((split.scheme, split.netloc, split.path, "", ""))
            if stripped and stripped not in candidate_urls:
                candidate_urls.append(stripped)

        session = requests.Session()
        retries = Retry(
            total=2,
            connect=2,
            read=2,
            status=2,
            backoff_factor=0.5,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET"],
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retries)
        session.mount("http://", adapter)
        session.mount("https://", adapter)

        header_profiles = [
            {
                "User-Agent": (
                    "Mozilla/5.0 (X11; Linux x86_64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/123.0.0.0 Safari/537.36"
                ),
                "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
                "Accept-Language": "zh-TW,zh;q=0.9,en-US;q=0.8,en;q=0.7",
                "Referer": origin,
                "Connection": "keep-alive",
            },
            {
                "User-Agent": "Mozilla/5.0",
                "Accept": "*/*",
            },
        ]

        last_error = None
        for candidate_url in candidate_urls:
            for headers in header_profiles:
                try:
                    response = session.get(candidate_url, headers=headers, timeout=(5, 15), allow_redirects=True)
                    response.raise_for_status()

                    content_type = (response.headers.get("Content-Type") or "").lower()
                    if content_type and "image" not in content_type:
                        raise ValueError(f"URL did not return image content (Content-Type: {content_type})")

                    image = Image.open(io.BytesIO(response.content)).convert('RGB')
                    return image
                except Exception as e:
                    last_error = e

        raise RuntimeError(f"Failed to fetch image from URL: {url} ({last_error})")
    
    def predict(
        self,
        image_base64: Optional[str] = None,
        image_url: Optional[str] = None,
        image_pil: Optional[Image.Image] = None,
        debug: bool = False
    ) -> Dict:
        """
        預測圖片是否為 AI 生成
        
        Args:
            image_base64: Base64 編碼的圖片
            image_url: 圖片 URL
            image_pil: PIL Image 對象
            
        Returns:
            {
                'score': float (0-1, 0=real, 1=fake/AIGC),
                'confidence': float,
                'label': str,
                'threshold': float,
                'concept_scores': [300 floats],  # 300 維概念分數
                'top_concepts': [  # 前 top-5 概念
                    {'name': str, 'score': float, 'rank': int}, ...
                ]
            }
        """
        # 檢查模型是否已載入
        if not self.loaded:
            logger.warning("Image AIGC Model not loaded, returning dummy prediction")
            return {
                'score': 0.5,  # 中立分數
                'confidence': 0.0,
                'label': 'Unknown',
                'threshold': self.threshold,
                'error': 'Model not loaded',
                'concept_scores': [],
                'top_concepts': []
            }
        
        try:
            # 加載圖片
            if image_pil is not None:
                image = image_pil
            elif image_base64 is not None:
                image = self._load_image_from_base64(image_base64)
            elif image_url is not None:
                image = self._load_image_from_url(image_url)
            else:
                raise ValueError("No image provided")
            
            # 確保圖片是 RGB 模式
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Inference
            with torch.no_grad():
                # Step 1: 使用 BLIP2 提取圖像特徵 (1408 維)
                pixel_values = self.blip2_processor(image, return_tensors="pt")['pixel_values'].to(self.device)
                image_features = self.blip2_vision_model(pixel_values).pooler_output  # [1, 1408]
                
                # Step 2: 運行 CBM encoder 的 300 個分類器
                # Predictor 在訓練時使用的是 300 維 sigmoid probabilities。
                concept_probs = []
                concept_scores = []
                for class_idx in range(300):
                    logit = self.encoder(image_features, classifier_index=class_idx)  # [1, 1]
                    prob_tensor = torch.sigmoid(logit)
                    concept_probs.append(prob_tensor)
                    concept_scores.append(prob_tensor[0, 0].item())
                
                concepts = torch.cat(concept_probs, dim=-1)  # [1, 300]
                
                # Step 3: Predictor 基於 concepts 預測最終分數
                final_logits = self.predictor(concepts)  # [1, 1]
                final_logit = final_logits[0, 0].item()
                
                # 使用 sigmoid 得到概率
                fake_prob = torch.sigmoid(final_logits[0, 0]).item()
            
            # 根據閾值判定
            is_fake = fake_prob > self.threshold
            
            # 找出 top-10 concepts
            concept_scores_np = np.array(concept_scores)
            top_indices = np.argsort(-concept_scores_np)[:10]  # 取 top-10
            top_concepts = [
                {
                    'rank': i + 1,
                    'name': self.class_names[idx] if idx < len(self.class_names) else f"concept_{idx}",
                    'score': float(concept_scores[idx]),
                    'index': int(idx)
                }
                for i, idx in enumerate(top_indices)
            ]
            
            result = {
                'score': fake_prob,
                'confidence': abs(fake_prob - 0.5) * 2,  # 距離 0.5 越遠，confidence 越高
                'label': 'AI-generated' if is_fake else 'Real',
                'threshold': self.threshold,
                'probability': fake_prob,
                'details': f"AI-generated probability: {fake_prob:.4f} (threshold={self.threshold:.2f})",
                'concept_scores': [float(s) for s in concept_scores],  # 完整 300 維
                'top_concepts': top_concepts  # Top-10 概念
            }

            if debug:
                result['debug'] = {
                    'predictor_logit': float(final_logit),
                    'concept_stats': {
                        'mean': float(concept_scores_np.mean()),
                        'std': float(concept_scores_np.std()),
                        'min': float(concept_scores_np.min()),
                        'max': float(concept_scores_np.max()),
                        'num_gt_0_9': int((concept_scores_np > 0.9).sum()),
                        'num_lt_0_1': int((concept_scores_np < 0.1).sum())
                    }
                }
            
            return result
            
        except Exception as e:
            logger.error(f"Image AIGC prediction error: {e}")
            raise


class ModelInference:
    """
    統一的模型推理接口
    整合三個模型的推理結果
    """
    
    def __init__(
        self,
        text_aigc_path: Optional[str] = None,
        text_intent_path: Optional[str] = None,
        image_encoder_path: Optional[str] = None,
        image_predictor_path: Optional[str] = None,
        load_text_aigc: bool = False,
        load_text_intent: bool = False,
        load_image_aigc: bool = True
    ):
        """初始化所有模型"""
        logger.info("Initializing ModelInference...")
        
        # 載入 Text AIGC Model
        if load_text_aigc:
            try:
                self.text_aigc_model = TextAIGCModel(
                    model_path=text_aigc_path or "text_aigc/model/roberta-fake-news-detection-final"
                )
            except Exception as e:
                logger.error(f"Text AIGC Model initialization failed: {e}")
                self.text_aigc_model = None
        else:
            logger.info("Text AIGC Model disabled in config")
            self.text_aigc_model = None
        
        # 載入 Text Intent Model
        if load_text_intent:
            try:
                self.text_intent_model = TextIntentModel(
                    model_path=text_intent_path or "text_intent/checkpoints/final"
                )
            except Exception as e:
                logger.error(f"Text Intent Model initialization failed: {e}")
                self.text_intent_model = None
        else:
            logger.info("Text Intent Model disabled in config")
            self.text_intent_model = None
        
        # 載入 Image AIGC Model
        if load_image_aigc:
            try:
                self.image_aigc_model = ImageAIGCModel(
                    encoder_path=image_encoder_path or "checkpoints/image/cbm-encoder.pt",
                    predictor_path=image_predictor_path or "checkpoints/image/cbm-predictor.pt"
                )
            except Exception as e:
                logger.error(f"Image AIGC Model initialization failed: {e}")
                self.image_aigc_model = None
        else:
            logger.info("Image AIGC Model disabled in config")
            self.image_aigc_model = None
        
        logger.info("ModelInference initialized")
    
    def predict_all(
        self,
        text: str,
        image_base64: Optional[str] = None,
        image_url: Optional[str] = None,
        debug_image_aigc: bool = False
    ) -> Dict:
        """
        運行所有模型並返回結果
        
        Args:
            text: 新聞文本
            image_base64: Base64 編碼的圖片（可選）
            image_url: 圖片 URL（可選）
            
        Returns:
            {
                'text_aigc': {...},
                'text_intent': {...},
                'image_aigc': {...} or None
            }
        """
        results = {}
        
        # Text AIGC
        if self.text_aigc_model:
            try:
                results['text_aigc'] = self.text_aigc_model.predict(text)
            except Exception as e:
                logger.error(f"Text AIGC prediction failed: {e}")
                results['text_aigc'] = None
        else:
            results['text_aigc'] = None
        
        # Text Intent
        if self.text_intent_model:
            try:
                results['text_intent'] = self.text_intent_model.predict(text)
            except Exception as e:
                logger.error(f"Text Intent prediction failed: {e}")
                results['text_intent'] = None
        else:
            results['text_intent'] = None
        
        # Image AIGC
        if self.image_aigc_model and (image_base64 or image_url):
            try:
                results['image_aigc'] = self.image_aigc_model.predict(
                    image_base64=image_base64,
                    image_url=image_url,
                    debug=debug_image_aigc
                )
            except Exception as e:
                logger.error(f"Image AIGC prediction failed: {e}")
                results['image_aigc'] = None
        else:
            results['image_aigc'] = None
        
        return results


# 測試代碼
if __name__ == "__main__":
    # 測試 Text AIGC Model
    print("Testing Text AIGC Model...")
    try:
        text_model = TextAIGCModel()
        test_text = "這是一則測試新聞內容。"
        result = text_model.predict(test_text)
        print(f"Result: {result}")
    except Exception as e:
        print(f"Error: {e}")
    
    # 測試 Image AIGC Model
    print("\nTesting Image AIGC Model...")
    try:
        image_model = ImageAIGCModel()
        # 需要實際的圖片進行測試
        print("Image model loaded successfully")
    except Exception as e:
        print(f"Error: {e}")
