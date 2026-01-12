import easyocr
import numpy as np
from typing import List, Tuple, Dict


import torch


class OCRProcessor:
    def __init__(self, lang_list: List[str] = ["ch_sim", "en"], use_gpu: bool | None = None):
        """
        初始化 OCR 识别器

        参数:
            lang_list (List[str]): 支持的语言，例如 ["en"], ["ch_sim", "en"]
            use_gpu (bool): 是否使用 GPU
        """
        gpu_flag = torch.cuda.is_available() if use_gpu is None else use_gpu
        self.reader = easyocr.Reader(lang_list, gpu=gpu_flag)

    def read_text(self, image: np.ndarray) -> List[Tuple[str, float]]:
        """
        从图像中提取文本内容

        参数:
            image (ndarray): 输入图像（OpenCV 格式）

        返回:
            List[Tuple[text, confidence]]: 提取出的文本和置信度
        """
        results = self.reader.readtext(image)
        texts = [(text, conf) for (_, text, conf) in results]
        return texts

    def get_combined_text(
            self,
            image: np.ndarray,
            conf_threshold: float = 0.5,
            fallback_threshold: float = 0.1,
            debug: bool = True
    ) -> str:
        """
        提取文本并组合成一句话（自动容错 + 降级 + 日志）

        参数:
            image (ndarray): 输入图像（OpenCV 格式）
            conf_threshold (float): 首选最低置信度
            fallback_threshold (float): 若首选失败，降级使用的最低置信度
            debug (bool): 是否打印调试信息

        返回:
            str: 拼接后的文本字符串
        """
        if image is None:
            if debug:
                print("❌ 图像为空，无法进行 OCR 识别。")
            return ""

        results = self.read_text(image)

        if not results:
            if debug:
                print("⚠️ OCR 返回空结果。")
            return ""

        # 首次过滤：使用推荐阈值
        filtered = [text for text, conf in results if conf >= conf_threshold]

        if filtered:
            if debug:
                print(f"✅ 使用置信度 ≥ {conf_threshold} 提取到文本：{filtered}")
            return " ".join(filtered)

        # 若首轮失败，降级使用 fallback_threshold
        fallback = [text for text, conf in results if conf >= fallback_threshold]

        if fallback:
            if debug:
                print(f"⚠️ 首轮无结果，使用降级置信度 ≥ {fallback_threshold} 提取到：{fallback}")
            return " ".join(fallback)

        # 若仍然无结果，则打印所有结果供调试
        if debug:
            print(f"❌ 所有结果置信度过低。原始 OCR 输出如下：")
            for text, conf in results:
                print(f"  → '{text}' (conf: {conf:.2f})")

        return ""

