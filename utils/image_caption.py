import torch
import os
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
# from transformers import Blip2Processor, Blip2ForConditionalGeneration
from transformers import MarianMTModel, MarianTokenizer
from typing import Optional


class ImageCaptioner:
    def __init__(self,
                 model_dir: str = "models/blip-image-captioning-large",
                 device: Optional[str] = None,
                 translate: bool = True):
        """
        初始化图像描述模型

        参数:
            model_dir (str): 本地模型路径
            device (str): "cuda", "mps", or "cpu"
            translate (bool): 是否自动翻译成中文
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        model_id = model_dir if os.path.exists(model_dir) else "Salesforce/blip-image-captioning-large"
        self.processor = BlipProcessor.from_pretrained(model_id)
        self.model = BlipForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if "cuda" in self.device else torch.float32
        )
        self.model.to(self.device)
        # self.processor = Blip2Processor.from_pretrained(model_dir)
        # self.model = Blip2ForConditionalGeneration.from_pretrained(model_dir, torch_dtype=torch.float16 if "cuda" in self.device else torch.float32)
        # self.model.to(self.device)

        self.translate = translate
        if self.translate:
            trans_id = "models/opus-mt-en-zh" if os.path.exists("models/opus-mt-en-zh") else "Helsinki-NLP/opus-mt-en-zh"
            self.translator_tokenizer = MarianTokenizer.from_pretrained(trans_id)
            self.translator_model = MarianMTModel.from_pretrained(trans_id)

    def describe(self, image_path: str, max_tokens: int = 50) -> str:
        """
        生成图像的英文描述（自动翻译可选）

        参数:
            image_path (str): 图像文件路径
            max_tokens (int): 最大输出长度

        返回:
            str: 英文或中文描述
        """
        # 使用 PIL 读取图像
        image = Image.open(image_path).convert("RGB")

        # 编码图像
        inputs = self.processor(images=image, return_tensors="pt").to(
            self.device,
            torch.float16 if "cuda" in self.device else torch.float32
        )

        # 生成描述
        output = self.model.generate(**inputs, max_new_tokens=max_tokens)
        english_caption = self.processor.tokenizer.decode(output[0], skip_special_tokens=True)

        # 翻译（如开启）
        if self.translate:
            return self.translate_to_chinese(english_caption)
        else:
            return english_caption

    def translate_to_chinese(self, english_text: str) -> str:
        inputs = self.translator_tokenizer(english_text, return_tensors="pt", padding=True, truncation=True)
        # 将每个张量移动到 self.device
        for k in inputs:
            inputs[k] = inputs[k].to(self.device)

        self.translator_model.to(self.device)
        translated = self.translator_model.generate(**inputs)
        return self.translator_tokenizer.decode(translated[0], skip_special_tokens=True)

