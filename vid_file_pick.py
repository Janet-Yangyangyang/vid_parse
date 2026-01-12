"""
根据xlsx表格中的视频文件名清单，提取文件夹中的视频到新的文件夹
提取时按照表格清单顺序给文件名增加编号信息
"""

import os
import shutil
import pandas as pd

# === 配置项 ===
folder_path = r"E:\yangjinyu\dl_temp_save\笑料不断更"            # 原始文件夹路径
output_folder = r"E:\yangjinyu\dl_temp_save\笑料不断更\已使用\batch080901"     # 新文件夹路径（重命名后文件存放位置）
excel_path = r"E:\yangjinyu\test\input_ls\vids2pick.xlsx"    # 表格路径
file_column = "vid_name"                            # 表格中包含文件名的列名

# === 读取表格 ===
if excel_path.endswith(".csv"):
    df = pd.read_csv(excel_path)
else:
    df = pd.read_excel(excel_path)

file_list = df[file_column].dropna().tolist()

# === 创建输出文件夹（如果不存在）===
os.makedirs(output_folder, exist_ok=True)

# === 执行复制 + 重命名 ===
copied_count = 0
for idx, filename in enumerate(file_list, 1):
    src_path = os.path.join(folder_path, filename)
    if os.path.exists(src_path):
        new_filename = f"{idx:03d}_{filename}"
        dst_path = os.path.join(output_folder, new_filename)
        shutil.copy2(src_path, dst_path)  # 如果你想移动文件用 shutil.move()
        print(f"✅ 复制并重命名：{filename} → {new_filename}")
        copied_count += 1
    else:
        print(f"⚠️ 未找到文件：{filename}")

print(f"\n✅ 完成：共复制并重命名 {copied_count} 个文件到 {output_folder}")
