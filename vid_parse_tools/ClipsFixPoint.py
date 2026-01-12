"""
切割视频，固定切割时长如：5分钟，小于5分钟跳过，使用 GPU 加速（NVIDIA NVENC）
"""

import os
import subprocess
import json  # 加在 import 区域


def get_pixel_format(filepath):
    """使用 ffprobe 获取视频像素格式"""
    try:
        result = subprocess.run([
            "ffprobe",
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=pix_fmt",
            "-of", "json",
            filepath
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        data = json.loads(result.stdout.decode())
        return data["streams"][0]["pix_fmt"]
    except Exception as e:
        print(f"⚠️ 获取像素格式失败：{e}")
        return None

# r"E:\yangjinyu\test\input_videos"
# 设置你的视频文件所在目录
VIDEO_DIR = r"E:\yangjinyu\test\input_videos"
# 设置输出目录，避免和输入目录混淆
OUTPUT_DIR = r"E:\yangjinyu\test\outputs\clips"

# 支持的视频扩展名
VIDEO_EXTS = [".mp4", ".mov", ".mkv", ".avi", ".flv", ".webm"]

# 视频切割时长（单位：秒）
CLIP_DURATION = 150  # 每段5分钟

def split_video_with_ffmpeg(filepath, output_base_dir):
    try:
        filename = os.path.splitext(os.path.basename(filepath))[0]

        # 获取视频总时长
        result = subprocess.run([
            "ffprobe", "-v", "error", "-show_entries",
            "format=duration", "-of",
            "default=noprint_wrappers=1:nokey=1", filepath
        ], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

        duration = float(result.stdout.decode().strip())

        if duration < CLIP_DURATION:
            print(f"⏭️ 跳过：{filename}（时长 {duration:.2f}s 小于切割长度）")
            return

        pixel_format = get_pixel_format(filepath)
        needs_pix_fmt_conversion = pixel_format == "yuv420p10le"

        output_dir = os.path.join(output_base_dir, filename)
        os.makedirs(output_dir, exist_ok=True)

        for i, start in enumerate(range(0, int(duration), CLIP_DURATION)):
            end = min(start + CLIP_DURATION, int(duration))
            output_path = os.path.join(output_dir, f"{filename}_part{i + 1}.mp4")

            command = [
                "ffmpeg",
                "-hide_banner", "-loglevel", "error",
                "-init_hw_device", "cuda=cu:0", "-filter_hw_device", "cu",
                "-ss", str(start),
                "-i", filepath,
                "-t", str(end - start),
                "-c:v", "h264_nvenc",
                "-preset", "fast",
                "-cq", "23",
                "-c:a", "aac", "-b:a", "192k",
                "-y",  # 覆盖输出
                output_path
            ]

            # 如果是10-bit，需要降位深
            if needs_pix_fmt_conversion:
                command.insert(command.index("-c:v"), "-vf")
                command.insert(command.index("-c:v"), "format=yuv420p")

            subprocess.run(command, check=True)

        print(f"✅ 成功切割：{filename}")

    except Exception as e:
        print(f"❌ 切割失败：{filepath}, 错误：{e}")


def batch_split_videos(input_dir, output_dir):
    """批量切割目录下的视频文件，输出到独立目录"""
    for fname in os.listdir(input_dir):
        if fname.startswith("._"):
            continue
        if any(fname.lower().endswith(ext) for ext in VIDEO_EXTS):
            full_path = os.path.join(input_dir, fname)
            split_video_with_ffmpeg(full_path, output_dir)

if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    batch_split_videos(VIDEO_DIR, OUTPUT_DIR)
