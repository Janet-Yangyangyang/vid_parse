import os
import subprocess
from pathlib import Path
import torchaudio
import torch
from demucs.demucs import Demucs
from demucs.pretrained import get_model
from demucs.audio import convert_audio
from demucs.apply import apply_model


# ========== 配置 ==========
VIDEO_DIR = r"E:\yangjinyu\test\input_videos"     # 输入视频目录
AUDIO_DIR = os.path.join(VIDEO_DIR, "audio_temp")
OUTPUT_DIR = os.path.join(VIDEO_DIR, "output_mp3")
model_path = "./models/htdemucs.th" # 本地模型路径

# 加载本地模型
state = torch.load(model_path)
model = get_model(name=None, state=state)

os.makedirs(AUDIO_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ========== 加载本地模型 ==========
def load_local_model(model_path):
    print(f"🔍 正在从本地加载模型：{model_path}")
    state = torch.load(model_path, map_location=DEVICE)
    model = Demucs(**state['args']).to(DEVICE)
    model.load_state_dict(state['state'])
    model.eval()
    return model

# ========== 提取音频 ==========
def extract_audio(video_path, output_wav_path):
    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-vn", "-ac", "2", "-ar", "44100", "-f", "wav", str(output_wav_path)
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

# ========== 音轨分离 ==========
def separate_audio(audio_path, output_base_dir, model):
    wav, sr = torchaudio.load(audio_path)
    wav = convert_audio(wav, sr, model.samplerate, model.audio_channels)
    wav = wav.to(DEVICE)

    with torch.no_grad():
        sources = apply_model(model, wav.unsqueeze(0), shifts=0, split=True, device=DEVICE)[0]

    stems = dict(zip(model.sources, sources))

    # 保存 vocals（人声）
    vocals_path = os.path.join(output_base_dir, "vocals.wav")
    torchaudio.save(vocals_path, stems["vocals"].unsqueeze(0).cpu(), model.samplerate)

    # 合并其余音轨为背景声
    background_audio = sum(
        stems[src] for src in model.sources if src != "vocals"
    )
    background_path = os.path.join(output_base_dir, "background.wav")
    torchaudio.save(background_path, background_audio.unsqueeze(0).cpu(), model.samplerate)

    return vocals_path, background_path

# ========== 转为 MP3 ==========
def convert_to_mp3(wav_path, mp3_path):
    cmd = [
        "ffmpeg", "-y", "-i", wav_path,
        "-codec:a", "libmp3lame", "-qscale:a", "2", mp3_path
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

# ========== 主流程 ==========
def process_all_videos():
    model = load_local_model(model_path)

    video_files = [f for f in os.listdir(VIDEO_DIR)
                   if f.lower().endswith(('.mp4', '.mov', '.mkv', '.webm'))]
    print(f"共找到 {len(video_files)} 个视频文件。")

    for idx, video_file in enumerate(video_files, 1):
        base_name = Path(video_file).stem
        print(f"\n[{idx}/{len(video_files)}] 🎬 处理：{video_file}")

        video_path = os.path.join(VIDEO_DIR, video_file)
        wav_path = os.path.join(AUDIO_DIR, f"{base_name}.wav")
        output_subdir = os.path.join(OUTPUT_DIR, base_name)
        os.makedirs(output_subdir, exist_ok=True)

        extract_audio(video_path, wav_path)
        vocals_wav, background_wav = separate_audio(wav_path, output_subdir, model)

        # 转 MP3
        vocals_mp3 = os.path.join(output_subdir, "vocals.mp3")
        background_mp3 = os.path.join(output_subdir, "background.mp3")
        convert_to_mp3(vocals_wav, vocals_mp3)
        convert_to_mp3(background_wav, background_mp3)

        print(f"✅ 输出：{vocals_mp3}, {background_mp3}")

    print("\n🎉 所有视频处理完成！")

if __name__ == "__main__":
    process_all_videos()

"""
torch torchaudio cuda版本无法兼容
如果给torch降级，会影响其他脚本使用
卸载现有版本：
pip uninstall torch torchaudio -y
安装兼容版本（✅ 官方支持、带 cu118）：
pip install torch==2.1.2+cu118 torchaudio==2.1.2+cu118 -f https://download.pytorch.org/whl/torch_stable.html
"""
