import os
import csv
import chardet
import math

def detect_encoding(file_path):
    with open(file_path, 'rb') as f:
        raw_data = f.read(10000)
    result = chardet.detect(raw_data)
    return result['encoding'] or 'utf-8'

def seconds_to_srt_time(seconds):
    """
    将秒数转换为 SRT 时间格式（00:00:00,000）
    """
    try:
        seconds = float(seconds)
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        milliseconds = int(round((seconds - math.floor(seconds)) * 1000))
        return f"{hours:02}:{minutes:02}:{secs:02},{milliseconds:03}"
    except:
        return "00:00:00,000"  # fallback

def convert_csv_to_srt(csv_path, srt_path):
    encoding = detect_encoding(csv_path)
    with open(csv_path, 'r', encoding=encoding, errors='ignore') as csv_file:
        reader = csv.DictReader(csv_file)
        srt_lines = []
        index = 1

        for row in reader:
            try:
                start = seconds_to_srt_time(row.get("start", "").strip())
                end = seconds_to_srt_time(row.get("end", "").strip())
                text = row.get("text", "").strip()
                if not text:
                    continue

                srt_lines.append(f"{index}")
                srt_lines.append(f"{start} --> {end}")
                srt_lines.append(text)
                srt_lines.append("")
                index += 1
            except Exception as e:
                print(f"[跳过行] 错误行：{row}, 错误信息：{e}")
                continue

    with open(srt_path, 'w', encoding='utf-8') as srt_file:
        srt_file.write("\n".join(srt_lines))
    print(f"[完成 ✅] {os.path.basename(csv_path)} ➜ {os.path.basename(srt_path)}")

def batch_process_csvs(input_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    for filename in os.listdir(input_dir):
        if filename.lower().endswith('.csv'):
            csv_path = os.path.join(input_dir, filename)
            srt_filename = os.path.splitext(filename)[0] + ".srt"
            srt_path = os.path.join(output_dir, srt_filename)
            convert_csv_to_srt(csv_path, srt_path)

if __name__ == "__main__":
    input_folder = r"G:\ShareVideo\vid_share\二创素材\房屋焕新企划录\v2parse"
    output_folder = r"G:\ShareVideo\vid_share\二创素材\房屋焕新企划录\v2parse"
    # input_folder = r"E:\yangjinyu\dl_temp_save\动物离谱说\Csv2Srt"
    # output_folder = r"E:\yangjinyu\dl_temp_save\动物离谱说\Csv2Srt"
    print("📂 开始批量转换 CSV ➜ SRT ...")
    batch_process_csvs(input_folder, output_folder)
    print("🎉 全部处理完成！")
