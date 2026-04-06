import datetime
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer  # ROUGE分数计算
from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig
from peft import PeftModel, LoraConfig
from bert_score import score as bert_score_fn
from bert_score import BERTScorer
import evaluate
import torch
import numpy as np
import time, sys, logging, json, os, re, string
from typing import Dict, List, Tuple, Optional, Any
# from collections import defaultdict
from tqdm import tqdm
import pandas as pd

from model_load import model_loading, roberta_model_load
from dataloaders.data_helper import VQA_RAD_Loader, Slake_Loader
from smolvlm_inputs import prepare_smolvlm_eval_input
from medical_adapter import MedicalDetailAdapter, attach_medical_adapter

class Logger:
    def __init__(self, logger):
        self.logger = logger
        self.terminal = sys.stdout

    def write(self, message):
        # 写入终端
        self.terminal.write(message)
        # 写入日志文件（过滤空行和换行符）
        if message.strip():
            self.logger.info(message.strip())

    def flush(self):
        self.terminal.flush()


class MedicalVQAEvaluator:
    """医学VQA综合评估器"""

    def __init__(self, work_dir: str = '', use_bert_score: bool = True, use_meteor: bool = True):
        """
        初始化评估器
        """
        self.use_bert_score = use_bert_score
        self.use_meteor = use_meteor

        # 初始化ROUGE计算器
        self.rouge_scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        self.smooth_fn = SmoothingFunction().method1

        nltk_data_path = os.path.join(work_dir, 'nltk_data')

        if os.path.exists(nltk_data_path):
            print(f"正在加载离线 NLTK 数据: {nltk_data_path}")
            nltk.data.path.append(nltk_data_path)
        else:
            print(f"警告: 未找到 NLTK 离线数据目录: {nltk_data_path}")

        # 初始化METEOR
        self.meteor_metric = None
        if self.use_meteor:
            print("正在初始化 METEOR 指标...")
            try:
                # 预检：检查是否真的能找到 wordnet，避免 evaluate 内部卡死
                try:
                    nltk.data.find('corpora/wordnet')
                    nltk.data.find('tokenizers/punkt')
                    nltk.data.find('corpora/omw-1.4')
                except LookupError as e:
                    raise RuntimeError(f"NLTK 数据缺失，请检查路径配置。缺失项: {e}")

                # 定义本地路径
                local_metric_path = os.path.join(work_dir, 'metrics', 'meteor')
                # 检查路径是否存在
                if os.path.exists(local_metric_path):
                    print(f"正在从本地加载 METEOR 脚本: {local_metric_path}")
                    self.meteor_metric = evaluate.load(local_metric_path)
                else:
                    print("未找到本地 METEOR 脚本，尝试在线加载 (离线环境会失败)...")
                    self.meteor_metric = evaluate.load("meteor")

                print("METEOR 初始化成功")
            except Exception as e:
                print(f"警告: 无法加载 METEOR 指标, 将跳过该指标, 错误信息: {e}")
                self.use_meteor = False

        # 存储评估历史
        self.results_history = []

        # BLEU权重
        self.bleu_weights = [
            (1, 0, 0, 0),               # BLEU-1
            (0.5, 0.5, 0, 0),           # BLEU-2
            (0.33, 0.33, 0.33, 0),      # BLEU-3
            (0.25, 0.25, 0.25, 0.25)    # BLEU-4
        ]


    def calculate_bleu_scores(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """
        计算BLEU分数

        参数:
            predictions: 预测答案列表
            references: 参考答案列表

        返回:
            包含各阶BLEU分数的字典
        """
        bleu_scores = {f"BLEU-{i + 1}": [] for i in range(4)}

        for pred, ref in zip(predictions, references):
            # 将文本分割为单词列表
            pred_tokens = pred.split()
            ref_tokens = ref.split()

            # 计算各阶BLEU分数
            for i, weights in enumerate(self.bleu_weights):
                try:
                    score = sentence_bleu([ref_tokens], pred_tokens,
                                          weights=weights,
                                          smoothing_function=self.smooth_fn)
                    bleu_scores[f"BLEU-{i + 1}"].append(score)
                except:
                    bleu_scores[f"BLEU-{i + 1}"].append(0.0)

        # 计算平均值
        return {key: np.mean(scores) for key, scores in bleu_scores.items()}

    def calculate_rouge_scores(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """
        计算ROUGE分数

        参数:
            predictions: 预测答案列表
            references: 参考答案列表

        返回:
            包含各种ROUGE分数的字典
        """
        rouge_scores = {
            "ROUGE-1": {"precision": [], "recall": [], "f1": []},
            "ROUGE-2": {"precision": [], "recall": [], "f1": []},
            "ROUGE-L": {"precision": [], "recall": [], "f1": []}
        }

        for pred, ref in zip(predictions, references):
            scores = self.rouge_scorer.score(ref, pred)

            for rouge_type in ['rouge1', 'rouge2', 'rougeL']:
                key = rouge_type.replace('rouge', 'ROUGE-').upper()
                rouge_scores[key]["precision"].append(scores[rouge_type].precision)
                rouge_scores[key]["recall"].append(scores[rouge_type].recall)
                rouge_scores[key]["f1"].append(scores[rouge_type].fmeasure)

        # 计算平均值并重新组织数据结构
        result = {}
        for rouge_type in rouge_scores:
            result[f"{rouge_type}_precision"] = np.mean(rouge_scores[rouge_type]["precision"])
            result[f"{rouge_type}_recall"] = np.mean(rouge_scores[rouge_type]["recall"])
            result[f"{rouge_type}_f1"] = np.mean(rouge_scores[rouge_type]["f1"])

        return result

    def calculate_bert_score(self, predictions: List[str], references: List[str]) -> Optional[Dict[str, float]]:
        """
        计算BERTScore

        参数:
            predictions: 预测答案列表
            references: 参考答案列表

        返回:
            包含BERTScore指标的字典，如果不可用则返回None
        """
        try:
            target_model = "roberta-large"

            cache_path = os.path.join('models', 'pretrained_cache', target_model)
            model_path = roberta_model_load(target_model, cache_path, cache_path)
            if not os.path.exists(model_path):
                print(f"找不到Bert模型缓存路径 {model_path}, 在线加载")
                # 计算BERTScore（使用默认的roberta-large模型）
                P, R, F1 = bert_score_fn(predictions, references, lang='en', verbose=False)
            else:
                print(f"找到Bert模型缓存路径 {model_path}")
                scorer = BERTScorer(
                    model_type=model_path,
                    num_layers=17,
                    lang=None,
                    rescale_with_baseline=False,
                    device=None
                )

                # 计算分数
                P, R, F1 = scorer.score(predictions, references)

            return {
                "BERTScore_precision": P.mean().item(),
                "BERTScore_recall": R.mean().item(),
                "BERTScore_f1": F1.mean().item(),
                "BERTScore_f1_std": F1.std().item()  # 标准差
            }
        except Exception as e:
            print(f"计算BERTScore时出错: {e}")
            return None

    def calculate_meteor_score(self, predictions: List[str], references: List[str]) -> Optional[Dict[str, float]]:
        """
        计算METEOR分数

        参数:
            predictions: 预测答案列表
            references: 参考答案列表

        返回:
            包含METEOR分数的字典，如果不可用则返回None
        """
        if not self.use_meteor or self.meteor_metric is None:
            return None

        try:
            # 计算METEOR分数
            result = self.meteor_metric.compute(predictions=predictions, references=references)
            return {"METEOR": result["meteor"]}
        except Exception as e:
            print(f"计算METEOR时出错: {e}")
            return None

    def normalize_text(self, text: str) -> str:
        """
        文本归一化 (VQA 评估的标准操作)
        转小写 -> 移除标点 -> 移除多余空格
        """
        text = str(text).lower()
        # 去除标点
        text = text.translate(str.maketrans('', '', string.punctuation))
        # 去除多余空格
        text = " ".join(text.split())
        return text

    def calculate_exact_match(self, predictions: List[str], references: List[str]) -> float:
        """计算精确匹配准确率 (Exact Match Accuracy)"""
        if not predictions:
            return 0.0
        correct = 0
        for pred, ref in zip(predictions, references):
            if self.normalize_text(pred) == self.normalize_text(ref):
                correct += 1
        return (correct / len(predictions)) * 100


    def comprehensive_evaluation(self, predictions: List[str], references: List[str],
                                 questions: Optional[List[str]] = None,
                                 answer_types: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        综合评估：自动区分 Open 和 Closed 类别

        参数:
            predictions: 预测答案列表
            references: 参考答案列表
            questions: 问题文本列表（可选）
            answer_types: 回答类型
        返回:
            包含所有评估指标的字典
        """
        print(f"开始综合评估，总样本数量: {len(predictions)}")
        results = {}

        predictions = [self.normalize_text(p) for p in predictions]
        references = [self.normalize_text(r) for r in references]

        # 拆分数据集 (Open vs Closed)
        open_preds, open_refs = [], []
        closed_preds, closed_refs = [], []

        for i in range(len(predictions)):
            p, r = predictions[i], references[i]
            # 如果数据集自带 answer_type 且标明了类型
            if answer_types and answer_types[i].upper() == 'CLOSED':
                closed_preds.append(p)
                closed_refs.append(r)
            elif answer_types and answer_types[i].upper() == 'OPEN':
                open_preds.append(p)
                open_refs.append(r)
            else:
                # 智能兜底判断：如果参考答案归一化后是 yes/no，强制归为 Closed
                if self.normalize_text(r) in ['yes', 'no']:
                    closed_preds.append(p)
                    closed_refs.append(r)
                else:
                    open_preds.append(p)
                    open_refs.append(r)

        print(f" -> 识别到 封闭式(Closed) 样本: {len(closed_preds)} 个")
        print(f" -> 识别到 开放式(Open) 样本: {len(open_preds)} 个")

        # 计算 Exact Match (总体 + 分类)
        print("计算精确匹配准确率 (Exact Match)...")
        results["Exact_Match_All"] = self.calculate_exact_match(predictions, references)
        if closed_preds:
            results["Exact_Match_Closed"] = self.calculate_exact_match(closed_preds, closed_refs)
        if open_preds:
            results["Exact_Match_Open"] = self.calculate_exact_match(open_preds, open_refs)

        # 计算 NLG 指标 (BLEU, ROUGE 等)
        print("计算 BLEU 分数...")
        results.update(self.calculate_bleu_scores(predictions, references))  # 整体 BLEU
        if open_preds:
            open_bleu = self.calculate_bleu_scores(open_preds, open_refs)
            for k, v in open_bleu.items():
                results[f"{k}_Open"] = v

        # ROUGE分数
        print("计算 ROUGE 分数...")
        results.update(self.calculate_rouge_scores(predictions, references))

        # BERTScore
        if self.use_bert_score:
            print("计算 BERTScore...")
            bert_results = self.calculate_bert_score(predictions, references)
            if bert_results: results.update(bert_results)

        # METEOR分数
        if self.use_meteor:
            print("计算 METEOR 分数...")
            meteor_results = self.calculate_meteor_score(predictions, references)
            if meteor_results: results.update(meteor_results)

        # 保存到历史记录
        self.results_history.append({"results": results})
        print("评估完成!\n")
        return results


def load_peft_model(base_model, adapter_path):
    """
    加载PEFT适配器

    参数:
        base_model: 基础模型
        adapter_path: 适配器路径
    返回:
        model: 加载了适配器的模型
    """
    try:
        model = PeftModel.from_pretrained(base_model, adapter_path, is_trainable=False)
        print(f"成功加载PEFT适配器: {adapter_path}")
        return model
    except Exception as e:
        print(f"PEFT适配器加载失败, 尝试普通加载: {e}")
        # 如果PEFT加载失败，尝试普通加载
        return base_model


def save_results_to_csv(results: Dict[str, Any], csv_path: str):
    """
    将评估结果保存到CSV文件

    参数:
        results: 完整的评估结果字典（与JSON相同结构）
        csv_path: CSV文件路径
    """
    try:
        # 创建一个扁平化的数据结构，方便保存到CSV
        flat_data = {}

        # 添加模型信息
        if "model_info" in results:
            for key, value in results["model_info"].items():
                flat_data[key] = str(value)

        # 添加数据集信息
        if "dataset_info" in results:
            for key, value in results["dataset_info"].items():
                flat_data[f"dataset_{key}"] = str(value)

        # 添加评估配置
        if "evaluation_config" in results:
            for key, value in results["evaluation_config"].items():
                flat_data[f"config_{key}"] = str(value)

        # 添加评估指标
        if "evaluation_metrics" in results:
            for key, value in results["evaluation_metrics"].items():
                flat_data[key] = value

        # 添加评估时间
        if "evaluation_duration_seconds" in results:
            flat_data["evaluation_duration_seconds"] = results["evaluation_duration_seconds"]

        # 添加时间戳
        flat_data["timestamp"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # 创建DataFrame并保存为CSV
        df = pd.DataFrame([flat_data])
        df.to_csv(csv_path, index=False, encoding='utf_8_sig')
        print(f"评估结果已保存到CSV文件: {csv_path}")

    except Exception as e:
        print(f"保存CSV文件时出错: {e}")


# 用于加载模型、运行推理、评估模型性能并保存结果
def evaluate_for_vqa(work_dir, output_dir, model_path, model_name, cache_dir, save_dir, res_dirname,
                     USE_QLORA=False, use_medical_adapter=None, dataset_name='VQA-RAD'):
    start_time = time.time()

    dataset_dir = os.path.join(work_dir, 'datasets', dataset_name)
    save_name = f'{model_name}_finetune'
    timestamp = int(start_time)

    # 设置断点权重文件的路径模板
    breakpoint_dir = os.path.join(output_dir, res_dirname, save_name)

    breakpoint_path = os.path.join(breakpoint_dir, 'query_token', f'best_checkpoint.pth')
    peft_adapter_path = os.path.join(breakpoint_dir, 'peft_adapter', f'best_checkpoint')
    # Medical Adapter 路径
    medical_adapter_path = os.path.join(breakpoint_dir, 'medical_adapter', 'best.pth')

    # 设置评估结果保存的JSON文件路径
    json_file_path = os.path.join(output_dir, res_dirname, 'evaluate', f'{model_name}_{dataset_name}_eval_res_{timestamp}.json')
    os.makedirs(os.path.dirname(json_file_path), exist_ok=True)

    # ============ 日志设置 ============
    # 使用脚本所在目录为基础，来构建日志文件夹的路径
    log_dir = os.path.join(output_dir, res_dirname, 'logs', save_name, 'eval_logs')
    # 如果文件夹不存在，就创建
    os.makedirs(log_dir, exist_ok=True)
    # 日志文件路径
    logging_path = os.path.join(log_dir, f'{save_name}_eval_{start_time}.txt')

    # logging.basicConfig(
    #     level=logging.INFO,
    #     format='%(asctime)s - %(levelname)s - %(message)s',
    #     handlers=[
    #         logging.FileHandler(logging_path, encoding='utf-8')
    #     ]
    # )
    # sys.stdout = Logger(logging.getLogger())

    # 获取根 Logger 并确保级别正确
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)  # 确保独立运行时也能接收 INFO 级别日志

    if root_logger.hasHandlers():
        root_logger.handlers.clear()

    # 创建并添加 Eval 专用的 FileHandler
    eval_file_handler = logging.FileHandler(logging_path, encoding='utf-8')
    eval_file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    root_logger.addHandler(eval_file_handler)

    # 判断是否独立运行
    # 检查 sys.stdout 是否已经是 Logger 类 (说明被 train.py 接管了)
    is_standalone = not isinstance(sys.stdout, Logger)

    original_stdout = None

    if is_standalone:
        print(f"[模式检测] 独立运行模式。正在初始化控制台输出...")
        # 独立运行时，需要把 print 劫持到 logger 里
        original_stdout = sys.stdout
        sys.stdout = Logger(root_logger)
    else:
        print(f"[模式检测] 训练调用模式。复用现有 Logger，仅添加额外文件输出")

    print(f"评估日志将写入: {logging_path}")

    # ============ PEFT配置 ============
    bnb_config = None

    if USE_QLORA:
        print(f"使用QLoRA微调模式")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16
        )

    # ============ Dataloader ============
    # 初始化数据加载器 评估时不需要shuffle
    try:
        dl_test = None
        if dataset_name == 'VQA-RAD':
            test_csv_name = 'VQA_RAD_Dataset_Public.csv'
            dl_test = VQA_RAD_Loader(dataset_dir, test_csv_name, batch_size=1, shuffle=False)
        elif dataset_name == 'Slake':
            test_json_name = 'test.json'
            dl_test = Slake_Loader(dataset_dir, test_json_name, batch_size=1, shuffle=False)

        # 获取测试数据集的总样本数
        total_num = dl_test.num_samples

    except Exception as e:
        print(f"测试数据加载失败: {e}")
        print(f"请检查数据路径是否存在")
        return

    # ============ model load ============
    # 加载SmolVLM模型和处理器
    print("正在加载SmolVLM模型...")
    try:
        processor, base_model = model_loading(model_path, cache_dir, save_dir, USE_QLORA=USE_QLORA,
                                              bnb_config=bnb_config)
        print("基础模型加载成功!")
    except Exception as e:
        print(f"模型加载失败: {e}")
        print("请检查网络连接或模型名称是否正确")
        return

    # =========== 加载 Medical Adapter ===========
    should_mount = False
    if use_medical_adapter is True:
        should_mount = True
    elif use_medical_adapter is False:
        should_mount = False
    else:  # None
        if os.path.exists(medical_adapter_path):
            print(f"检测到 Medical Adapter 权重文件，准备挂载...")
            should_mount = True
        else:
            print(f"未检测到 Medical Adapter 权重，将评估 Base 模型")
            should_mount = False

    if should_mount:
        print("正在挂载 Medical Adapter...")
        try:
            # 获取维度
            vision_dim = base_model.config.vision_config.hidden_size

            # 获取 Base Model 的 dtype
            try:
                base_dtype = next(base_model.model.vision_model.parameters()).dtype
            except:
                base_dtype = torch.float32

            # 初始化适配器
            adapter = MedicalDetailAdapter(embed_dim=vision_dim)
            adapter = adapter.to(device=base_model.device, dtype=base_dtype)

            # 挂载结构
            base_model = attach_medical_adapter(base_model, adapter)

            # 加载权重
            if os.path.exists(medical_adapter_path):
                print(f"加载 Medical Adapter 权重: {medical_adapter_path}")
                adapter_state = torch.load(medical_adapter_path, map_location=base_model.device)
                base_model.medical_adapter.load_state_dict(adapter_state)
                print("Medical Adapter 权重加载成功！")
            else:
                # 如果use_medical_adapter=True 但没文件
                raise FileNotFoundError(f"参数要求使用 Adapter，但未找到权重文件: {medical_adapter_path}")

        except Exception as e:
            print(f"Medical Adapter 挂载失败: {e}")
            return
    else:
        print("跳过 Medical Adapter 挂载")

    # ============ 加载 LoRA or checkpoint 权重 ============
    model_type = "base_model"
    # 检查断点路径类型（文件或目录）
    # 先尝试加载为PEFT适配器（如果存在适配器目录）
    if os.path.exists(peft_adapter_path):
        print(f"检测到PEFT适配器: {peft_adapter_path}")
        model = load_peft_model(base_model, peft_adapter_path)
        model_type = "peft_adapter"
    # 尝试加载普通权重文件
    elif os.path.exists(breakpoint_path):
        print(f"加载权重文件: {breakpoint_path}")
        try:
            # 加载权重到基础模型
            state_dict = torch.load(breakpoint_path, weights_only=True)
            base_model.load_state_dict(state_dict, strict=False)
            model = base_model
            print("权重文件加载成功!")
            model_type = "breakpoint"
        except Exception as e:
            print(f"权重文件加载失败: {e}")
            model = base_model
    else:
        print("未找到PEFT适配器或权重文件，使用基础模型")
        model = base_model

    # ============ evaluate ============
    # 将模型设置为评估模式
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    print(f"开始评估，总样本数: {total_num}")
    print(f"使用设备: {device}")

    # 收集所有预测和参考
    all_predictions = []
    all_references = []
    all_questions = []
    all_image_ids = []
    all_answer_types = []  # 问题类型

    # 初始化评估器
    evaluator = MedicalVQAEvaluator(work_dir=work_dir, use_bert_score=True, use_meteor=True)

    evaluated_count = 0

    # 遍历测试数据集
    for i in tqdm(range(total_num), desc="测试进度"):
        # 获取第i个样本
        batch = dl_test.dataset[i]
        if batch is None: continue

        # 提取样本中的图像、问题和答案
        image = batch['image']
        question = batch['question']
        answer = str(batch['answer'])
        img_id = batch['image_name']
        ans_type = batch.get('answer_type', 'Unknown')  # 问题类型

        try:
            # 使用处理器预处理图像和文本，并转换为PyTorch张量
            # inputs = processor(images=image, text=question, return_tensors="pt").to(device="cuda", dtype=torch.float16)
            inputs = prepare_smolvlm_eval_input(processor, image, question, device)

            # 获取输入序列的长度，用于后续切片
            input_ids_len = inputs['input_ids'].shape[1]

            # 使用模型生成答案（进行推理）
            with torch.inference_mode():
                generated_ids = model.generate(
                    **inputs,
                    num_beams=2,  # Beam Search（束搜索）
                    # do_sample=True,  # 启用采样
                    # temperature=0.6, # 控制随机性
                    max_new_tokens=50,  # 限制生成的最大token数
                    repetition_penalty=1.2,  # 重复惩罚
                    pad_token_id=processor.tokenizer.pad_token_id,
                    eos_token_id=processor.tokenizer.eos_token_id,
                    use_cache=True
                )

            # 只解码新生成的 tokens
            new_tokens = generated_ids[:, input_ids_len:]

            # 解码生成的token ID为文本
            # generated_full_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
            # generated_text = generated_full_text.split("Assistant:", 1)[1].strip() if "Assistant:" in generated_full_text else generated_full_text
            generated_text = processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()

            print(f"Q:{question}")
            print(f"A:{generated_text}")
            print(f"R:{answer}")

            # 保存结果
            all_predictions.append(generated_text)
            all_references.append(answer)
            all_questions.append(question)
            all_image_ids.append(img_id)
            all_answer_types.append(ans_type)  # 记录类型

            evaluated_count += 1

        except Exception as e:
            print(f"处理样本 {i} 时出错: {e}")
            continue

    print(f"\n评估完成!")
    print(f"成功评估: {evaluated_count} 个样本")

    if evaluated_count == 0:
        print(f"未能评估任何样本，无法计算评估指标")
        return

    # 执行综合评估
    evaluation_results = evaluator.comprehensive_evaluation(
        predictions=all_predictions,
        references=all_references,
        questions=all_questions,
        answer_types=all_answer_types
    )

    # ============ 打印评估结果 ============
    print("\n" + "=" * 80)
    print("评估结果:")

    print("\n【准确率 (Exact Match Accuracy)】")
    print(f"  总体准确率 (Overall) : {evaluation_results.get('Exact_Match_All', 0):.2f}%")
    if 'Exact_Match_Closed' in evaluation_results:
        print(f"  封闭式问题 (Closed)  : {evaluation_results.get('Exact_Match_Closed', 0):.2f}%")
    if 'Exact_Match_Open' in evaluation_results:
        print(f"  开放式问题 (Open)    : {evaluation_results.get('Exact_Match_Open', 0):.2f}%")

    print("\n【自然语言生成指标 (NLG Metrics)】")
    for i in range(1, 5):
        key_all = f"BLEU-{i}"
        key_open = f"BLEU-{i}_Open"
        val_all = evaluation_results.get(key_all, 0)
        val_open = evaluation_results.get(key_open, 0)

        # 并排打印 Overall 和 Open，对比感极强
        print(f"  BLEU-{i:<2} | 总体: {val_all:.4f} | 仅开放式(Open): {val_open:.4f}")

    # ROUGE分数
    print(f"\nROUGE分数 (F1):")
    for rouge_type in ['ROUGE-1', 'ROUGE-2', 'ROUGE-L']:
        key = f"{rouge_type}_f1"
        if key in evaluation_results:
            print(f"  {rouge_type}: {evaluation_results[key]:.4f}")

    # BERTScore
    if evaluation_results.get("BERTScore_f1"):
        print(f"\nBERTScore:")
        print(f"  Precision: {evaluation_results.get('BERTScore_precision', 0):.4f}")
        print(f"  Recall: {evaluation_results.get('BERTScore_recall', 0):.4f}")
        print(
            f"  F1: {evaluation_results.get('BERTScore_f1', 0):.4f} ± {evaluation_results.get('BERTScore_f1_std', 0):.4f}")

    # METEOR
    if evaluation_results.get("METEOR"):
        print(f"\nMETEOR: {evaluation_results.get('METEOR', 0):.4f}")

    print("\n" + "=" * 80)

    # ============ 保存评估结果 ============
    print("\n保存评估结果...")

    # 构建完整的结果数据结构
    full_results = {
        "model_info": {
            "model_name": model_name,
            "model_type": model_type,
            "model_path": model_path,
            "peft_adapter_used": model_type == "peft_adapter"
        },
        "dataset_info": {
            "name": dataset_name,
            # "organ_type": image_organ,
            "total_samples": total_num,
            "evaluated_samples": evaluated_count
        },
        "evaluation_metrics": evaluation_results,
        "evaluation_duration_seconds": time.time() - start_time
    }

    # 保存到JSON文件
    with open(json_file_path, 'w', encoding='utf-8') as f:
        json.dump(full_results, f, indent=2, ensure_ascii=False)

    print(f"综合评估结果已保存到JSON文件: {json_file_path}")

    # 设置CSV文件路径
    csv_file_path = os.path.join(output_dir, res_dirname, 'evaluate', f'{model_name}_{dataset_name}_eval_res_{timestamp}.csv')
    os.makedirs(os.path.dirname(csv_file_path), exist_ok=True)

    # 同时保存到CSV文件
    save_results_to_csv(full_results, csv_file_path)

    print(f"综合评估结果已保存到csv文件: {csv_file_path}")

    df_details = pd.DataFrame({
        'Image_ID': all_image_ids,
        'Question': all_questions,
        'Reference': all_references,
        'Prediction': all_predictions
    })

    # 设置详细结果的保存路径
    details_csv_path = os.path.join(output_dir, res_dirname, 'evaluate',
                                    f'{model_name}_{dataset_name}_eval_details_{timestamp}.csv')
    os.makedirs(os.path.dirname(details_csv_path), exist_ok=True)

    # 保存为 CSV
    df_details.to_csv(details_csv_path, index=False, encoding='utf_8_sig')

    print(f"详细预测数据已保存到: {details_csv_path}")

    # ============ 评估结束：清理日志环境 ============
    eval_file_handler.close()
    root_logger.removeHandler(eval_file_handler)

    if is_standalone and original_stdout is not None:
        sys.stdout = original_stdout


if __name__ == "__main__":
    start_time = time.time()

    work_dir = ''
    # 获取当前脚本所在目录的绝对路径
    if '__file__' in globals():
        work_dir = os.path.dirname(os.path.abspath(__file__))
    else:
        # 在Jupyter中使用当前工作目录
        work_dir = os.getcwd()
    print(f"当前代码目录: {work_dir}")

    # 输出目录
    output_dir = work_dir

    model_size = "2.2B"  # "256M" , "500M", 或 "2.2B"
    model_path = f"HuggingFaceTB/SmolVLM-{model_size}-Instruct"
    model_name = f'smolvlm-{model_size}-Instruct'
    res_dirname = 'res'
    USE_QLORA = False
    use_medical_adapter = True

    cache_dir = os.path.join(work_dir, 'models', 'pretrained_cache', model_name)
    save_dir = os.path.join(output_dir, 'models', 'pretrained_cache', model_name)
    os.makedirs(save_dir, exist_ok=True)

    datasets = ['VQA-RAD', 'Slake', 'MIMIC']

    evaluate_for_vqa(work_dir=work_dir, output_dir=output_dir, model_path=model_path,
                     model_name=model_name, cache_dir=cache_dir, save_dir=save_dir, res_dirname=res_dirname,
                     USE_QLORA=USE_QLORA, use_medical_adapter=use_medical_adapter, dataset_name=datasets[1])

    end_time = time.time() - start_time
    print('Finished.')
    print(f'Running time : {end_time:.2f}')
