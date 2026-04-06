import json
import pandas as pd
import csv

def json_to_csv(json_file, csv_file):
    """
    将VQA-RAD的JSON文件转换为CSV格式
    
    参数:
        json_file: 输入的JSON文件路径
        csv_file: 输出的CSV文件路径
    """
    # 读取JSON文件
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 转换为DataFrame
    df = pd.DataFrame(data)
    
    # 保存为CSV
    df.to_csv(csv_file, index=False, encoding='utf-8')
    print(f"JSON文件已成功转换为CSV: {csv_file}")
    
    # 显示转换后的数据信息
    print(f"数据形状: {df.shape}")
    print(f"数据列: {df.columns.tolist()}")
    print(f"样本数量: {len(df)}")
    
    return df

def convert_vqa_rad_to_csv():
    """转换VQA-RAD数据集的主要函数"""
    # 示例使用
    json_file = "..\datasets\VQA-RAD\VQA_RAD_Dataset_Public.json"
    csv_file = "..\datasets\VQA-RAD\VQA_RAD_Dataset_Public.csv"
    
    # 转换
    df = json_to_csv(json_file, csv_file)
    
    # 显示前几行数据
    print("\n数据预览:")
    print(df.head())
    
    return df

if __name__ == "__main__":
    convert_vqa_rad_to_csv()