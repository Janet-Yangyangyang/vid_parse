import os
import subprocess

# 输入 .webm 视频所在目录
# E:\yangjinyu\dl_temp_save\歌手2025纯享\EP6
# G:\ShareVideo\vid_share\二创素材\笑料不断更\long
input_dir = r"G:\ShareVideo\vid_share\二创素材\笑料不断更\long"  # 替换为你的路径

# 输出目录
output_dir = os.path.join(input_dir, "converted_mp4_high_quality")
os.makedirs(output_dir, exist_ok=True)

# 遍历所有 webm 文件
for fname in os.listdir(input_dir):
    if fname.lower().endswith(".webm"):
        input_path = os.path.join(input_dir, fname)
        output_name = os.path.splitext(fname)[0] + ".mp4"
        output_path = os.path.join(output_dir, output_name)

        print(f"🔄 转换中: {fname} -> {output_name}")
        result = subprocess.run([
            "ffmpeg",
            "-i", input_path,
            "-c:v", "h264_nvenc",  # 使用 NVIDIA NVENC 编码器
            "-preset", "slow",     # 高压缩比、低速度
            "-crf", "18",          # 高质量视频（可调至17/16更高）
            "-c:a", "aac",
            "-b:a", "192k",        # 更好的音频质量
            output_path
        ])

        if result.returncode == 0:
            print(f"✅ 成功转换: {output_name}")
        else:
            print(f"❌ 转换失败: {fname}")

print("\n🎉 所有 WebM 文件高质量转换完成。")