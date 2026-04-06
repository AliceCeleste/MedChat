import os
import json
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms


class SlakeDataset(Dataset):
    def __init__(self, json_path, img_dir, transform=None):
        """
        Args:
            json_path (str): train.json 的文件路径
            img_dir (str): imgs/ 文件夹的根目录路径
            transform (callable, optional): 应用于图像的预处理/增强
        """
        self.img_dir = img_dir
        self.transform = transform

        # 1. 加载 JSON 数据
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"找不到标注文件: {json_path}")

        with open(json_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)

        # 过滤掉损坏的数据条目（可选）
        self.data = [x for x in self.data if 'img_name' in x and 'question' in x]
        print(f"成功加载 SLAKE 数据集，共 {len(self.data)} 条数据。")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        # SLAKE 的 img_name 格式通常为 "xmlab0/source.jpg" 或直接文件名
        img_name = item.get('img_name')
        img_path = os.path.join(self.img_dir, img_name)

        try:
            image = Image.open(img_path).convert('RGB')
        except (FileNotFoundError, OSError):
            # 如果找不到图片，打印警告并返回一张全黑图防止崩溃（或抛出异常）
            print(f"警告: 无法读取图片 {img_path}")
            image = Image.new('RGB', (224, 224), (0, 0, 0))

        if self.transform:
            image = self.transform(image)

        question = item.get('question', '')
        answer = item.get('answer', '')
        # 如果需要区分中英文，可以读取 'q_lang' 字段
        # lang = item.get('q_lang', 'en')

        return {
            "image": image,
            "question": question,
            "answer": answer,
            "img_id": item.get('img_id', idx)
        }


if __name__ == "__main__":

    json_file = "../datasets/Slake/train.json"
    img_folder = "../datasets/Slake/imgs"

    # 定义图像预处理 (Resize + 转 Tensor)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # 实例化数据集
    try:
        dataset = SlakeDataset(json_path=json_file, img_dir=img_folder, transform=transform)

        # 测试读取第一个样本
        sample = dataset[0]
        print("\n--- 样本示例 ---")
        print(f"Image Shape: {sample['image'].shape}")
        print(f"Question: {sample['question']}")
        print(f"Answer: {sample['answer']}")

        # 创建 DataLoader
        from torch.utils.data import DataLoader

        dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

    except FileNotFoundError as e:
        print(f"错误: {e}")