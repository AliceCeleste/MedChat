import pandas as pd
import numpy as np
import os

def split_csv(input_file, output_files, ratios, random_state=42, shuffle=True, header=True):
    """
    使用pandas将CSV文件按比例拆分为多个文件
    
    参数：
    input_file: 输入CSV文件路径
    output_files: 输出文件路径列表
    ratios: 拆分比例列表（例如：[0.7, 0.2, 0.1]）
    random_state: 随机种子，确保结果可重复
    shuffle: 是否打乱数据
    header: 原始文件是否有表头
    """
    
    # 验证参数
    if len(output_files) != len(ratios):
        raise ValueError("输出文件数量必须与比例数量相同")
    
    if abs(sum(ratios) - 1.0) > 0.0001:
        raise ValueError("比例之和必须为1")
    
    # 读取CSV文件
    print(f"正在读取文件: {input_file}")
    df = pd.read_csv(input_file)
    print(f"读取完成，总行数: {len(df)}")
    
    # 打乱数据
    if shuffle:
        df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    
    # 计算每个部分的大小
    n_samples = len(df)
    split_points = []
    cumulative = 0
    
    for i, ratio in enumerate(ratios[:-1]):
        cumulative += ratio
        split_points.append(int(n_samples * cumulative))
    
    # 拆分数据
    splits = np.split(df, split_points)
    
    # 保存到文件
    for i, (split_df, output_file) in enumerate(zip(splits, output_files)):
        split_df.to_csv(output_file, index=False, header=header)
        print(f"文件 {output_file} 已保存，行数: {len(split_df)} (比例: {ratios[i]:.2%})")
    
    print("拆分完成！")

# 使用示例
if __name__ == "__main__":
    # 示例配置
    input_csv = "..\datasets\VQA-RAD\VQA_RAD_Dataset_Public.csv"  # 输入文件
    output_files = ["..\datasets\VQA-RAD\VQA_RAD_Dataset_train.csv",
                    "..\datasets\VQA-RAD\VQA_RAD_Dataset_val.csv",
                    "..\datasets\VQA-RAD\VQA_RAD_Dataset_test.csv"]  # 输出文件
    ratios = [0.7, 0.2, 0.1]  # 拆分比例
    
    split_csv(input_csv, output_files, ratios)