# 注意事项
## 创建环境，仅首次需要
\\ python3 -m venv venv
### 使用py3.10创建虚拟环境
python3.10 -m venv venv
## 激活环境
venv\Scripts\activate
### powershell激活
venv\Scripts\Activate.ps1
## 在虚拟环境中安装依赖
### 先安装pytorch
pip install torch torchvision torchaudio
### 再安装其他
pip install -r requirements.txt


## 亲测pycharm无法识别python自己创建的环境，还是得用uv
### 先用powershell在PyProject下安装了uv
pip install uv
#### 创建环境
uv venv
#### 激活环境
 .venv\Scripts\activate
#### uv有自己适配的依赖文件，用uv安装依赖
uv pip install -r pyproject.toml
uv pip install moviepy
#### 执行代码
##### 在终端执行
uv venv exec python vid_content_parse_local.py

##### 在pycham中，一起用虚拟环境的情况下
 uv run python vid_content_parse_local.py
 

# model.bin 模型转换为safetensor
✅ 支持的模型类型
模型类别	加载类
翻译/Seq2Seq	AutoModelForSeq2SeqLM
文本生成	AutoModelForCausalLM
图像分类	AutoModelForImageClassification
问答	AutoModelForQuestionAnswering
分词任务	AutoModelForTokenClassification
图文生成（如 BLIP）	AutoModelForVision2Seq
其他未识别模型	AutoModel fallback


## 虚拟环境中运行脚本：convert_bin_to_safetensors.py
