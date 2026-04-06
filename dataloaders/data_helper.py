import random
import torch
import pandas as pd
import numpy as np
from PIL import Image, ImageDraw
import os
import json
import re
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader



class QALoader:
    """
    通用医学问答数据加载器类
    支持批处理和迭代器协议
    用于加载和处理医学图像问答数据集
    """

    def __init__(self, base_dir, csv_filename, image_path, batch_size=1, shuffle=False):
        """
        初始化QALoader

        参数:
            base_dir: 数据集路径
            csv_filename: csv文件名
            image_path: 图像文件存储路径
            batch_size: 批次大小
            shuffle: 是否打乱数据
        """
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.longest = 200  # 设置最大序列长度，用于padding
        self.image_path = image_path

        # 读取CSV文件
        csv_path = os.path.join(base_dir, csv_filename)
        df = pd.read_csv(csv_path)

        # 从CSV中提取各列数据
        self.study_ids = df['study_id'].tolist()
        self.subject_ids = df['subject_id'].tolist()
        self.dicom_ids = df['dicom_id'].tolist()
        self.questions = df['question'].tolist()
        self.answers = df['answer'].tolist()

        self.num_samples = len(self.questions)
        self.indices = list(range(self.num_samples))

        if self.shuffle:
            random.shuffle(self.indices)

    def __len__(self):
        """返回批次数量"""
        return (self.num_samples + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        """创建迭代器"""
        self.current_idx = 0
        if self.shuffle:
            random.shuffle(self.indices)
        return self

    def __next__(self):
        """获取下一个批次"""
        # 使用循环确保返回有效的批次
        while self.current_idx < self.num_samples:
            # 获取当前批次的索引
            end_idx = min(self.current_idx + self.batch_size, self.num_samples)
            batch_indices = self.indices[self.current_idx:end_idx]
            self.current_idx = end_idx

            # 收集批次数据
            batch_images = []
            batch_questions = []
            batch_answers = []

            for idx in batch_indices:
                # 构建图像文件路径
                subid = self.subject_ids[idx]
                sid = self.study_ids[idx]
                dicomid = self.dicom_ids[idx]

                try:
                    # 按照原始路径格式构建
                    image_path = os.path.join(
                        self.image_path,
                        f"p{str(subid)[:2]}",
                        f"p{subid}",
                        f"s{sid}",
                        f"{dicomid}.jpg"
                    )

                    # 加载图像
                    image = Image.open(image_path)
                    batch_images.append(image)
                    batch_questions.append(self.questions[idx])
                    batch_answers.append(self.answers[idx])

                except Exception as e:
                    print(f"加载图像失败 (索引 {idx}, 路径 {image_path}): {e}")
                    continue

            # 如果批次中有图像，返回批次数据
            if len(batch_images) > 0:
                return {
                    'images': batch_images,
                    'questions': batch_questions,
                    'answers': batch_answers,
                    'batch_size': len(batch_images)
                }
            # 否则打印警告并继续处理下一个批次
            else:
                print(f"Warning: 批次 {batch_indices} 中的图像全部加载失败，跳过该批次")
                continue  # 继续while循环，处理下一个批次

        # 如果所有批次都处理完，抛出StopIteration
        raise StopIteration

    def reset(self):
        """重置数据加载器"""
        self.current_idx = 0
        if self.shuffle:
            random.shuffle(self.indices)

    def next_sample(self, idx):
        """
        获取指定索引的样本

        参数:
            idx: 样本索引

        返回:
            包含图像、问题和答案的字典
        """
        if idx >= self.num_samples:
            return None

        # 获取指定索引的ID信息
        sid = self.study_ids[idx]
        subid = self.subject_ids[idx]
        dicomid = self.dicom_ids[idx]

        # 构建图像文件路径
        image_path = os.path.join(
            self.image_path,
            f"p{str(subid)[:2]}",
            f"p{subid}",
            f"s{sid}",
            f"{dicomid}.jpg"
        )

        try:
            image = Image.open(image_path)
            return {
                'image': image,
                'question': self.questions[idx],
                'answer': self.answers[idx]
            }
        except Exception as e:
            print(f"加载图像失败 (索引 {idx}, 路径 {image_path}): {e}")
            return None

    def next_batch(self):
        """获取下一个批次"""
        try:
            return self.__next__()
        except StopIteration:
            return None


class VQA_RAD_Dataset(Dataset):
    """
    VQA-RAD医学视觉问答数据集 Dataset 类
    专门用于处理VQA-RAD数据集
    """

    def __init__(self, base_dir, csv_filename):
        """
        初始化VQA_RAD_Dataset

        参数:
            base_dir: VQA-RAD数据集路径
            csv_filename: CSV文件名
        """
        self.dataset_dir = base_dir
        self.longest = 200  # 设置最大序列长度

        csv_path = os.path.join(base_dir, csv_filename)
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"找不到标注文件: {csv_path}")

        # 从CSV中提取各列数据
        df = pd.read_csv(csv_path)

        # 存储所有数据
        self.image_names = df['image_name'].tolist()
        self.image_organs = df['image_organ'].tolist()
        self.questions = df['question'].tolist()
        self.question_types = df['question_type'].tolist()
        self.answers = df['answer'].tolist()
        self.answer_types = df['answer_type'].tolist()

        print(f"VQA-RAD数据集初始化完成: {len(self.image_names)} 个样本")

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, idx):
        image_name = self.image_names[idx]
        image_path = os.path.join(self.dataset_dir, "VQA_RAD_Image_Folder", image_name)

        try:
            # 统一转换为 RGB 模式，避免部分灰度图在模型中维度不匹配
            image = Image.open(image_path).convert('RGB')

        except Exception as e:
            print(f"加载图像 {image_path} 失败: {e}")
            return None  # 返回 None，交由 collate_fn 过滤

        return {
            'image': image,
            'question': self.questions[idx],
            'answer': self.answers[idx],
            'image_name': image_name,
            'question_type': self.question_types[idx],
            'answer_type': self.answer_types[idx],
            'image_organ': self.image_organs[idx]
        }


def VQA_RAD_Loader(base_dir, csv_filename, batch_size=1, shuffle=False, num_workers=4, **kwargs):
    """
    VQA-RAD 工厂函数：创建并返回一个标准的 DataLoader
    """
    # 实例化 Dataset
    dataset = VQA_RAD_Dataset(base_dir, csv_filename, **kwargs)

    # collate_fn: 定义如何把多个样本打包成一个 batch
    def custom_collate(batch):
        # 过滤掉加载失败的样本 (None)
        batch = [b for b in batch if b is not None]
        if len(batch) == 0:
            return None

        return {
            'images': [b['image'] for b in batch],  # PIL 列表
            'questions': [b['question'] for b in batch],
            'answers': [b['answer'] for b in batch],
            'question_types': [b['question_type'] for b in batch],
            'answer_types': [b['answer_type'] for b in batch],
            'image_organs': [b['image_organ'] for b in batch],
            'batch_size': len(batch)
        }

    # 实例化 DataLoader
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=custom_collate,
        num_workers=num_workers,
        pin_memory=True  # 开启以加速数据向 GPU 的传输
    )

    # 挂载额外属性以兼容可能依赖该属性的旧代码
    loader.num_samples = len(dataset)

    return loader


class Slake_Dataset(Dataset):
    """
    SLAKE医学视觉问答数据集加载器
    支持混合 Mask 生成策略: Semantic Segmentation -> Object Detection -> Black Mask
    """

    def __init__(self, base_dir, json_filename, img_dir_name="imgs", mask_size=(384, 384)):
        """
        参数:
            base_dir: SLAKE数据集根路径 (包含 imgs/, mask.txt)
            json_filename: 标注文件名 (如 'train.json')
            mask_size: Mask 统一缩放的大小 (与模型输入一致)
        """

        self.base_dir = base_dir
        self.img_dir = os.path.join(base_dir, img_dir_name)

        # 加载主标注文件
        json_path = os.path.join(base_dir, json_filename)
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"找不到标注文件: {json_path}")

        with open(json_path, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)

        self.data = [item for item in raw_data if item.get('q_lang') == 'en']

        # 加载 mask.txt 语义映射表
        self.semantic_map = self._load_semantic_map(os.path.join(base_dir, 'mask.txt'))
        self.regex_patterns = {
            word: re.compile(r'\b' + re.escape(word.lower()) + r'\b')
            for word in self.semantic_map.keys() if word.strip()
        }

        # 全量预加载所有 detection.json，解决多进程缓存失效和死锁问题
        self.detection_database = self._preload_all_detections()

        # Mask 预处理 (注意：不再需要 ToTensor，我们直接返回 Numpy 并在 Collate_fn 中转换，速度更快)
        self.mask_size = mask_size

        print(f"Slake数据集初始化完成: {len(self.data)} 样本, 语义标签数: {len(self.semantic_map)}")

    def _preload_all_detections(self):
        """一次性扫描所有图片目录，预加载检测框数据（支持多 bbox）"""
        det_db = {}
        # 遍历 data 获取所有唯一的图片所在目录
        unique_img_dirs = set(os.path.dirname(os.path.join(self.img_dir, item['img_name'])) for item in self.data)

        for folder_path in unique_img_dirs:
            det_path = os.path.join(folder_path, 'detection.json')

            if os.path.exists(det_path):
                try:
                    with open(det_path, 'r', encoding='utf-8') as f:
                        raw_dets = json.load(f)
                    folder_det_dict = {}
                    for d_item in raw_dets:
                        for k, v in d_item.items():
                            key = k.lower()
                            # 如果 key 不存在，创建 list
                            if key not in folder_det_dict:
                                folder_det_dict[key] = []

                            # v 是 [x, y, w, h]
                            folder_det_dict[key].append(v)

                    det_db[folder_path] = folder_det_dict
                except Exception:
                    det_db[folder_path] = {}
            else:
                det_db[folder_path] = {}

        return det_db

    def _load_semantic_map(self, txt_path):
        """解析 mask.txt，建立从 器官名 到 像素值 的映射"""
        mapping = {}
        if not os.path.exists(txt_path):
            print(f"Warning: mask.txt not found at {txt_path}")
            return mapping

        with open(txt_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if ':' in line:
                    val_str, name = line.split(':', 1)
                    # 统一转小写，去空格
                    mapping[name.strip().lower()] = int(val_str)
        return mapping

    def _normalize_medical_term(self, text: str) -> str:
        """
        医学变体词归一化补丁
        专门处理 infiltration/infiltrate, opacity/opacities 等常见变体
        """
        text = text.lower()
        # 定义替换规则：将变体映射为基础形态
        replacements = {
            r'\bopacities\b': 'opacity',
            r'\binfiltrations?\b': 'infiltrate', # 统一下沉到 infiltrate
            r'\binfiltrates?\b': 'infiltrate',   # 统一下沉到 infiltrate
            r'\bnodules?\b': 'nodule',
            r'\bmasses\b': 'mass',
            r'\blesions?\b': 'lesion',
            r'\beffusions?\b': 'effusion'
        }
        for pattern, repl in replacements.items():
            text = re.sub(pattern, repl, text)
        return text

    def _get_target_keywords(self, question, answer, location, available_det_labels):
        """
        提取目标关键词

        参数:
            question: 问题文本
            answer: 答案文本
            location: 样本中预定义的器官/位置信息
            available_det_labels: 当前这张图 detection.json 里实际包含的标签列表
        """
        # 构造搜索文本
        text = self._normalize_medical_term(f"{question} {answer}".lower())
        location_lower = str(location).lower() if location else ""

        targets = set()

        # === 从文本中精准提取候选词 (Mask.txt 的器官名 + Detection 的标签名) ===
        # 获取所有可能的候选器官或病灶名称
        candidate_words = set(self.semantic_map.keys()) | set(available_det_labels)

        # 文本匹配：使用正则单词边界 \b 进行过滤
        for word in candidate_words:
            # 跳过空字符串
            if not word.strip():
                continue

            # 优先使用预编译的正则
            pattern = self.regex_patterns.get(word, re.compile(r'\b' + re.escape(word.lower()) + r'\b'))
            if pattern.search(text):
                targets.add(word.lower())

        # === 处理抽象问题或泛指问题 ===
        # 如果没有找到具体器官名，或者问题涉及“异常”、“疾病”等泛指概念
        abstract_keywords = ["abnormal", "disease", "illness", "finding", "problem", "mass", "lesion"]
        # 泛指词匹配允许子串匹配（如 abnormal 匹配 abnormality），故沿用简单的 'in'
        is_abstract_question = any(k in text for k in abstract_keywords)

        if len(targets) == 0 or is_abstract_question:
            # 将该图像中所有已知的检测框（Ground Truth）都作为引导目标
            targets.update([label.lower() for label in available_det_labels])

        # === 兜底逻辑 ===
        # location 通常是数据集提供的大类信息，如果有效，始终将其作为关注区域
        if location_lower and location_lower not in ('nan', 'none'):
            targets.add(location_lower)

        return list(targets)

    def _generate_mask(self, img_folder, img_size, targets, detection_data):
        """生成 Mask (返回 2D Numpy Array)"""
        w, h = img_size
        final_mask = np.zeros((h, w), dtype=np.uint8)
        found_mask = False

        # --- 策略 A: 语义分割 (mask.png) ---
        # 优先寻找 mask.txt 中定义的器官
        mask_png_path = os.path.join(img_folder, 'mask.png')
        if os.path.exists(mask_png_path):
            try:
                with Image.open(mask_png_path) as sem_img:
                    # 强制将读取的掩码图调整为与原图一致的 (w, h)，防止 Numpy 赋值越界崩溃
                    sem_img = sem_img.resize((w, h), Image.Resampling.NEAREST)
                    sem_arr = np.array(sem_img)

                    # 安全提取单通道
                    # 如果是 RGB 或 RGBA，类别 ID 通常等值存储在 R, G, B 中，我们直接取第 0 个通道 (R通道)
                    if sem_img.mode in ['RGB', 'RGBA']:
                        sem_arr = sem_arr[:, :, 0]

                # “假 Mask” (原图) 过滤器
                # 真实的语义分割图通常只有背景(0) + 几个器官ID，Unique 值很少。
                unique_vals = np.unique(sem_arr)
                if len(unique_vals) <= 20:
                    # 正常的语义匹配逻辑
                    for target in targets:
                        # 精确匹配
                        if target in self.semantic_map:
                            pixel_val = self.semantic_map[target]
                            if pixel_val in unique_vals:
                                final_mask[sem_arr == pixel_val] = 255
                                found_mask = True

                        # 模糊匹配 (针对 Location 兜底)
                        else:
                            for sem_name, pixel_val in self.semantic_map.items():
                                if target in sem_name and pixel_val in unique_vals:
                                    final_mask[sem_arr == pixel_val] = 255
                                    found_mask = True
            except Exception:
                pass

        # --- 策略 B: 目标检测 (detection.json) ---
        # 如果 Mask 还是全黑 (或者我们需要叠加病灶信息)，尝试 Detection
        if detection_data and not found_mask:  # 如果有检测数据
            try:
                # 不再转换回 PIL 画图，直接用 numpy 切片
                for target in targets:
                    # 尝试在 detection 字典里找
                    matched_boxes = set()

                    # 精确匹配
                    if target in detection_data:
                        for bbox in detection_data[target]:
                            matched_boxes.add(tuple(bbox))  # list 转 tuple 以便哈希去重

                    # 模糊匹配
                    for det_key, bbox_list in detection_data.items():
                        # 跳过已经精确匹配过的 key
                        if det_key == target:
                            continue
                        if target in det_key or det_key in target:
                            for bbox in bbox_list:
                                matched_boxes.add(tuple(bbox))

                    # 绘制所有 bbox
                    for (x, y, bw, bh) in matched_boxes:
                        x1 = max(0, int(x))
                        y1 = max(0, int(y))
                        x2 = min(w, int(x + bw))
                        y2 = min(h, int(y + bh))

                        if x2 > x1 and y2 > y1:
                            final_mask[y1:y2, x1:x2] = 255
                            found_mask = True

            except Exception as e:
                print(f"detection data error: {e}")
                pass

        # 使用 PIL 调整大小并返回 numpy
        mask_img = Image.fromarray(final_mask, mode='L').resize(self.mask_size, Image.Resampling.NEAREST)
        return np.array(mask_img)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        img_rel_path = item.get('img_name')
        img_path = os.path.join(self.img_dir, img_rel_path)
        img_folder = os.path.dirname(img_path)

        # 读取原图
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # image = Image.new('RGB', (384, 384), (0, 0, 0))
            return None  # 返回 None，交由 collate_fn 过滤

        # 提取问答信息
        question = item.get('question', '')
        answer = str(item.get('answer', ''))
        location = item.get('location', '')  # e.g. "Lung"
        question_type = item.get('content_type', 'General')

        if question_type in ["Modality", "Plane", "KG"]:
            # 全局问题：直接返回全黑 Mask，跳过后续所有计算
            mask_array = np.zeros(self.mask_size, dtype=np.uint8)
        else:
            # 局部问题：走正常的 Mask 提取与生成逻辑
            # 从预加载的数据库中直接极速读取
            det_data_dict = self.detection_database.get(img_folder, {})
            det_labels = list(det_data_dict.keys())

            # 生成目标列表, 传入det_labels，这样如果答案是 "Mass"，且 json 里有 "Mass"，它就会被加入 targets
            targets = self._get_target_keywords(question, answer, location, det_labels)

            # 返回 numpy array，因为 PyTorch 的 DataLoader 收集 numpy 远比收集 PIL 快
            mask_array = self._generate_mask(img_folder, image.size, targets, det_data_dict)

        return {
            'image': image,
            'mask': mask_array,
            'question': question,
            'answer': answer,
            'image_name': img_rel_path,
            'question_type': question_type,
            'answer_type': item.get('answer_type', 'Unknown'),
            'image_organ': location,
            'modality': item.get('modality', 'Unknown')
        }


def Slake_Loader(base_dir, json_filename, batch_size=1, shuffle=False, num_workers=4, **kwargs):
    """
    工厂函数：创建并返回一个标准的 DataLoader，但接口保持不变。
    """
    # 实例化 Dataset
    dataset = Slake_Dataset(base_dir, json_filename, **kwargs)

    # collate_fn: 定义如何把多个样本打包成一个 batch
    def custom_collate(batch):
        # 过滤 None
        batch = [b for b in batch if b is not None]
        if len(batch) == 0:
            return None

        # 在这里统一将 Numpy 转换为 Tensor，并增加 Channel 维度
        # 结果形状为 [B, 1, H, W]
        masks_tensor = torch.from_numpy(np.stack([b['mask'] for b in batch])).unsqueeze(1).float() / 255.0

        return {
            'images': [b['image'] for b in batch],
            'masks': masks_tensor,
            'questions': [b['question'] for b in batch],
            'answers': [b['answer'] for b in batch],
            'question_types': [b['question_type'] for b in batch],
            'answer_types': [b['answer_type'] for b in batch],
            'image_organs': [b['image_organ'] for b in batch],
            'modalities': [b['modality'] for b in batch],
            'batch_size': len(batch)
        }

    # 实例化 DataLoader
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=custom_collate,  # 使用自定义打包逻辑
        num_workers=num_workers,  # 默认开启4进程加速
        pin_memory=True  # 加速 GPU 传输
    )

    loader.num_samples = len(dataset)

    return loader