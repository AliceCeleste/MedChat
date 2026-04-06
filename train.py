import torch
from transformers import get_cosine_schedule_with_warmup

from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig
from peft import LoraConfig, prepare_model_for_kbit_training, get_peft_model, PeftModel
from accelerate import Accelerator
from tqdm import tqdm
import os
import time
import json
import pandas as pd

import logging, sys, random
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


from validate import validate, validate_batch
from smolvlm_inputs import prepare_smolvlm_inputs
from finetune_param import TrainableParam, ModelTrainConfig, save_train_config
from dataloaders.data_helper import QALoader, VQA_RAD_Loader, Slake_Loader
from model_load import model_loading
from medical_adapter import MedicalDetailAdapter, attach_medical_adapter, save_adapter_weight
# 导入绘图模块
from trainable_param_visualize import create_visualizer, VisualizationConfig
from utils.plot_utils2 import PaperPlotter, JournalStyle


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

class SegLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, pred_sigmoid, target):
        # 1. BCE Loss
        eps = 1e-7
        pred_clamped = torch.clamp(pred_sigmoid, eps, 1.0 - eps)
        bce = F.binary_cross_entropy(pred_clamped, target)

        # 2. Dice Loss
        smooth = 1e-5

        pred_flat = pred_sigmoid.view(pred_sigmoid.size(0), -1)
        target_flat = target.view(target.size(0), -1)

        intersection = (pred_flat * target_flat).sum(1)
        union = pred_flat.sum(1) + target_flat.sum(1)

        # 计算 Dice 系数
        dice_score = (2. * intersection + smooth) / (union + smooth)
        dice_loss = 1 - dice_score

        # 返回平均 Loss
        return bce + dice_loss.mean()


# 设置随机种子
def set_seed(seed=12345):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def check_envs():
    # 基本PyTorch信息
    print(f"PyTorch版本: {torch.__version__}")
    print(f"Python版本: {sys.version}")
    print(f"CUDA是否可用: {torch.cuda.is_available()}")
    # GPU详细信息
    if torch.cuda.is_available():
        print(f"CUDA版本: {torch.version.cuda}")
        print(f"可用的GPU数量: {torch.cuda.device_count()}")
    else:
        print("没有可用的GPU设备")


def save_checkpoint(model, save_path, change_params, iter_num, is_best=False):
    # PEFT模型，保存整个适配器
    if hasattr(model, 'peft_config') and model.peft_config is not None:
        save_path = os.path.join(save_path, 'peft_adapter')
        os.makedirs(save_path, exist_ok=True)
        # 保存PEFT适配器
        if is_best:
            save_dir = os.path.join(save_path, 'best_checkpoint')
        else:
            save_dir = os.path.join(save_path, f'peft_adapter_{iter_num}')

        model.save_pretrained(save_dir)
        print(f'PEFT适配器已保存到: {save_dir}')
        return

    # 非PEFT模型, 只保存训练过的参数，而不是整个模型
    save_param = {}
    all_param = model.state_dict()  # 获取模型所有参数的状态字典

    for name_param in all_param:
        # 只保存可训练参数
        if name_param in change_params:
            # print(name_param)
            save_param.update({name_param: all_param[name_param]})

    save_path = os.path.join(save_path, 'query_token')
    os.makedirs(save_path, exist_ok=True)

    if is_best:
        finall_save_path = os.path.join(save_path, 'best_checkpoint.pth')
    else:
        finall_save_path = os.path.join(save_path, f'query_token_{iter_num}.pth')

    torch.save(save_param, finall_save_path)
    print(f'模型已保存到: {finall_save_path}')


def setup_peft(model, USE_LORA=False, USE_QLORA=False, lora_config=None):
    """PEFT设置"""
    if not (USE_LORA or USE_QLORA):
        return model

    print(f"设置{'Q' if USE_QLORA else ''}LoRA配置...")

    # 如果未提供lora_config，使用默认配置
    if lora_config is None:
        lora_config = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.2,
            target_modules=['down_proj', 'o_proj', 'k_proj', 'q_proj', 'gate_proj', 'up_proj', 'v_proj'],
            task_type="CAUSAL_LM",
            use_dora=False if USE_QLORA else True,
            init_lora_weights="gaussian"
        )

    lora_config.inference_mode = False  # 设置为训练模式

    if USE_QLORA:
        model = prepare_model_for_kbit_training(model)

    # 应用LoRA适配器
    model = get_peft_model(model, lora_config)

    # 打印可训练参数信息
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"可训练参数: {trainable_params:,} / {total_params:,} ({trainable_params / total_params * 100:.2f}%)")

    return model


def train(work_dir, output_dir, image_path, model_path, model_name, cache_dir, save_dir, res_dirname,
          USE_LORA, USE_QLORA, max_epoch, batch_size, dataset_name, use_medical_adapter, USE_MASK,
          is_breakpoint, breakpoint_num):

    # ============ 训练配置 ============
    start_time = int(time.time())  # 时间戳

    set_seed(12345)

    os.environ['HUGGINGFACE_HUB_CACHE'] = cache_dir

    # 训练数据CSV文件
    train_dir = os.path.join(work_dir, 'datasets', dataset_name)
    print(f"train_dir = {train_dir}")

    save_name = f'{model_name}_finetune'
    save_path = os.path.join(output_dir, res_dirname, save_name)
    os.makedirs(save_path, exist_ok=True)

    learning_rate = 1e-5  # 学习率
    adapter_lr_multiplier = 10
    warmup_ratio = 0.1  # warmup比例

    # ============ 验证配置 ============
    val_freq = 1
    early_stop_patience = 3
    best_val_loss = float('inf')
    epochs_no_improve = 0

    # ============ 日志设置 ============
    # 使用脚本所在目录为基础，来构建日志文件夹的路径
    log_dir = os.path.join(output_dir, res_dirname, 'logs', save_name, 'train_logs')
    # 如果文件夹不存在，就创建
    os.makedirs(log_dir, exist_ok=True)
    # 日志文件路径
    logging_path = os.path.join(log_dir, f'{save_name}_train_{start_time}.txt')

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(logging_path, encoding='utf-8')
        ]
    )
    sys.stdout = Logger(logging.getLogger())

    # ============ PEFT配置 ============
    lora_config = None
    bnb_config = None

    if USE_LORA or USE_QLORA:
        print(f"使用{'Q' if USE_QLORA else ''}LoRA微调模式")
        lora_config = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.1,
            target_modules=['down_proj', 'o_proj', 'k_proj', 'q_proj', 'gate_proj', 'up_proj', 'v_proj'],
            task_type="CAUSAL_LM",
            use_dora=False if USE_QLORA else True,
            init_lora_weights="gaussian"
        )

        if USE_QLORA:
            print("启用QLoRA (4-bit量化)")
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16
            )

    # ============ 加载SmolVLM模型============
    # 加载预训练模型并移动到GPU
    print("正在加载完整模型...")
    try:
        processor, model = model_loading(model_path, cache_dir, save_dir, USE_QLORA, bnb_config)
        print("SmolVLM模型加载完成")
    except Exception as e:
        print(f"模型加载失败: {e}")
        print("请检查网络连接或模型名称是否正确")
        return

    # ============ 初始化并挂载医学适配器 ============
    if use_medical_adapter:
        print("正在初始化 Medical Detail Adapter...")
        # 自动获取视觉维度
        vision_dim = model.config.vision_config.hidden_size
        adapter = MedicalDetailAdapter(embed_dim=vision_dim).to(model.device)

        # 如果是QLoRA，需转为半精度以匹配计算
        if USE_QLORA:
            adapter = adapter.to(torch.bfloat16)

        # 挂载到模型
        model = attach_medical_adapter(model, adapter)
        print("Medical Detail Adapter 挂载成功！")
    else:
        print("跳过 Medical Detail Adapter 挂载，仅训练 Base Model")

    # ============ 断点续训 ============
    peft_loaded = False
    # 是否从断点继续训练
    if is_breakpoint:
        # 加载断点模型参数
        print(f"准备从断点恢复: iter {breakpoint_num}")
        checkpoint_path = os.path.join(save_path, 'query_token', f'query_token_{breakpoint_num}.pth')
        peft_adapter_path = os.path.join(save_path, 'peft_adapter', f'peft_adapter_{breakpoint_num}')
        try:
            if USE_LORA or USE_QLORA:
                # 加载PEFT适配器
                model = PeftModel.from_pretrained(
                    model,
                    peft_adapter_path,
                    is_trainable=True
                )
                peft_loaded = True
                print(f"LoRA 权重加载成功: {peft_adapter_path}")
            else:
                model.load_state_dict(torch.load(checkpoint_path), strict=False)
                print(f"模型断点权重加载成功: {checkpoint_path}")

            if use_medical_adapter:
                # 加载 Medical Adapter 的断点
                adapter_checkpoint = os.path.join(save_path, 'medical_adapter', f'adapter_{breakpoint_num}.pth')
                if os.path.exists(adapter_checkpoint):
                    model.medical_adapter.load_state_dict(torch.load(adapter_checkpoint, weights_only=True))
                    print(f"Medical Adapter 从断点加载成功: {adapter_checkpoint}")
                else:
                    print("Warning: 未找到 Medical Adapter 的断点文件，将重新初始化！")
            print(f"从断点加载成功!")
        except Exception as e:
            print(f"断点加载失败: {e}")

    # ============ 应用PEFT ============
    if (USE_LORA or USE_QLORA) and not peft_loaded:
        print("初始化新的 LoRA 适配器...")
        model = setup_peft(model, USE_LORA, USE_QLORA, lora_config)

    # ============ 梯度检查点 ============
    try:
        model.supports_gradient_checkpointing = True
        model.gradient_checkpointing_enable()   # 梯度检查点，节省内存
        model.enable_input_require_grads()      # 启用输入梯度
        model.config.use_cache = False          # 禁用缓存，避免与梯度检查点冲突
        print("梯度检查点已启用")
    except Exception as e:
        print(f'梯度检查点设置失败: {e}')

    # ============ 可训练参数设置 ============
    # 创建训练配置
    config = ModelTrainConfig()
    config.learning_rate = learning_rate  # 使用统一的学习率
    config.weight_decay = 0.01
    config.batch_size = batch_size

    # 模块开启状态
    config.train_adapter = use_medical_adapter
    config.train_projector = True
    config.train_attention = True
    config.train_mlp = True
    config.train_embeddings = False
    config.train_norm = False

    config.train_vision = True
    config.vision_exclude_layers = None
    config.vision_train_last_n_layers = 2  # 视觉编码器：只微调最后 2 层

    config.llm_exclude_layers = None
    config.llm_train_last_n_layers = 4  # 语言模型：只微调最后 4 层

    # 保存配置
    config_file = os.path.join(output_dir, res_dirname, 'config', f'train_config_{model_name}_{start_time}.json')
    os.makedirs(os.path.dirname(config_file), exist_ok=True)
    save_train_config(config, config_file)

    # 创建可训练参数管理器
    trainable_param = TrainableParam(model)
    # 打印模型摘要
    trainable_param.print_model_summary()

    change_params = trainable_param.set_trainable_weights(
        config=config,
        use_peft=(USE_LORA or USE_QLORA)
    )

    # 获取配置信息
    param_config = trainable_param.get_trainable_param_config()
    print(f"\n可训练参数总数: {param_config['trainable_param_count']}")
    print(f"可训练参数比例: {param_config['trainable_params']}/{param_config['total_params']} = "
          f"{param_config['trainable_params'] / param_config['total_params']:.2%}")

    # ============ 参数可视化 ============
    if not (USE_LORA or USE_QLORA):
        try:
            # 创建可视化输出目录
            vis_output_dir = os.path.join(output_dir, res_dirname, 'train_figures', 'param_visual', f'{save_name}_{start_time}')
            os.makedirs(vis_output_dir, exist_ok=True)

            print("\n生成参数可视化图表...")
            print(f"可视化文件将保存到: {vis_output_dir}")

            # 创建可视化器
            visualizer = create_visualizer(
                trainable_param,
                model_name=model_name,
                config=VisualizationConfig(
                    dpi=600,
                    save_formats=["pdf", "png"],  # 同时生成PDF和PNG
                    pdf_dpi=600,  # PDF使用600 DPI
                    png_dpi=300,  # PNG使用300 DPI
                    single_column_width=3.54,
                    double_column_width=7.25,
                    font_family="Arial",
                    heatmap_colormap="viridis",
                    color_trainable="#1f77b4",
                    color_frozen="#7f7f7f"
                )
            )
            print("参数可视化完成！")
        except ImportError:
            print("\n注意: 参数可视化模块未导入，跳过可视化步骤")
        except Exception as e:
            print(f"\nWarning: 可视化失败 - {e}")

    # ============ 优化器和加速器设置 ============
    gradient_accumulation_steps_num = 4  # 梯度累积步数

    if use_medical_adapter:
        for name, param in model.medical_adapter.named_parameters():
            param.requires_grad = True
        print("Medical Adapter 梯度已开启。")

    # 定义不同组的学习率
    base_lr = config.learning_rate  # Base模型参数

    # 准备参数列表
    optimizer_grouped_parameters = []

    if use_medical_adapter:
        adapter_lr = base_lr * adapter_lr_multiplier  # Medical Adapter参数

        print(f"\n[参数分组策略]")
        print(f"Base LR: {base_lr:.2e}")
        print(f"Medical Adapter LR: {adapter_lr:.2e}")

        adapter_params = []
        base_params = []

        # 遍历所有命名参数
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue  # 跳过冻结的参数

            # 根据参数名判断
            if "medical_adapter" in name:
                adapter_params.append(param)
                # print(f"  -> 分组到 Adapter: {name}")
            else:
                base_params.append(param)

        optimizer_grouped_parameters = [
            {"params": base_params, "lr": base_lr, "weight_decay": 0.01},
            {"params": adapter_params, "lr": adapter_lr, "weight_decay": 0.05}
        ]

        # 安全性检查
        if len(adapter_params) == 0:
            print("\n警告: 未检测到 'medical_adapter' 参数！")
        else:
            print(f"已分离参数: Adapter组 {len(adapter_params)} 个, Base组 {len(base_params)} 个")
    else:
        print(f"\n[参数分组策略 - 仅 Base Model]")
        print(f"Base LR: {base_lr:.2e}")

        # 获取所有需要梯度的参数（此时只有 LoRA 或解冻的层）
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer_grouped_parameters = [
            {"params": trainable_params, "lr": base_lr, "weight_decay": 0.01}
        ]

    # 创建优化器
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters)
    print("优化器已创建 (AdamW)")

    # ============ DataLoader ============
    # 获取图像token ID
    # try:
    #     # image_token_id = processor.tokenizer.additional_special_tokens_ids[
    #     #     processor.tokenizer.additional_special_tokens.index("<image>")]
    #     image_token_id = processor.tokenizer.convert_tokens_to_ids("<image>")
    #     print(f"图像token ID: {image_token_id}")
    # except (ValueError, AttributeError) as e:
    #     print(f"获取图像token ID失败: {e}")
    #     image_token_id = None  # 设置为None，后续处理中会跳过

    print("加载数据...")
    try:
        dl_train = None
        # 创建训练数据加载器
        if dataset_name == 'VQA-RAD':
            train_csv_filename = 'VQA_RAD_Dataset_train.csv'
            dl_train = VQA_RAD_Loader(
                base_dir=train_dir,
                csv_filename=train_csv_filename,
                batch_size=config.batch_size,
                shuffle=True
            )
        elif dataset_name == 'Slake':
            train_json_filename = 'train.json'
            dl_train = Slake_Loader(
                base_dir=train_dir,
                json_filename=train_json_filename,
                batch_size=config.batch_size,
                shuffle=True
            )
        # elif dataset_name == 'MIMIC':
        #     dl_train = QALoader(train_dir, image_path) # 创建训练数据加载器

        print(f"训练数据加载成功，样本数量: {dl_train.num_samples}, 批次数量: {len(dl_train)}")

        dl_val = None
        if dataset_name == 'VQA-RAD':
            val_csv_filename = 'VQA_RAD_Dataset_val.csv'
            dl_val = VQA_RAD_Loader(
                base_dir=train_dir,
                csv_filename=val_csv_filename,
                batch_size=config.batch_size,
                shuffle=False
            )
        elif dataset_name == 'Slake':
            val_json_filename = 'validate.json'
            dl_val = Slake_Loader(
                base_dir=train_dir,
                json_filename=val_json_filename,
                batch_size=config.batch_size,
                shuffle=False
            )

        print(f"验证数据加载成功，样本数量: {dl_val.num_samples}, 批次数量: {len(dl_val)}")

    except Exception as e:
        print(f"数据加载失败: {e}")
        print(f"请检查数据路径是否存在")
        return

    # ============ 计算总训练步数并创建调度器 ============
    num_update_steps_per_epoch = len(dl_train) // gradient_accumulation_steps_num
    max_train_steps = max_epoch * num_update_steps_per_epoch
    warmup_steps = int(max_train_steps * warmup_ratio)

    print(f"\n训练配置:")
    print(f"  总epoch数: {max_epoch}")
    print(f"  每epoch更新步数: {num_update_steps_per_epoch}")
    print(f"  总训练步数: {max_train_steps}")
    print(f"  Warmup步数: {warmup_steps}")

    # 创建Transformers调度器（余弦退火warmup）
    lr_scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=max_train_steps,
        num_cycles=0.5  # 半周期余弦退火
    )

    # ============ 初始化Accelerator ============
    try:
        # 创建加速器
        accelerator = Accelerator(
            gradient_accumulation_steps=gradient_accumulation_steps_num
        )
        # 使用accelerator准备所有组件
        model, optimizer, lr_scheduler = accelerator.prepare(model, optimizer, lr_scheduler)
        print("加速器准备完成")
    except Exception as e:
        print(f"加速器准备失败，使用默认设置: {e}")
        accelerator = None

    # ============ 训练历史记录配置 ============
    history_dir = os.path.join(output_dir, res_dirname, 'train_history', f'{save_name}_{start_time}')
    os.makedirs(history_dir, exist_ok=True)

    # 训练历史数据结构
    training_history = {
        'epochs': [],  # epoch编号
        'train_losses': [],  # 训练损失
        'val_losses': [],  # 验证损失
        'learning_rates': [],  # 基础模型学习率
        'lr_adapter': [],  # 医学 Adapter 学习率
        'batch_losses': [],  # 批次损失
        'timestamps': [],  # 时间戳
        'config': {  # 训练配置
            'model_name': model_name,
            'model_path': model_path,
            'max_epoch': max_epoch,
            'learning_rate': learning_rate,
            'use_lora': USE_LORA,
            'use_qlora': USE_QLORA,
            'batch_size': config.batch_size,
            'gradient_accumulation_steps': gradient_accumulation_steps_num,
            'warmup_ratio': warmup_ratio
        }
    }

    # ============ 绘图器初始化 ============
    try:
        # 创建绘图器
        paper_plotter = PaperPlotter(
            journal_style=JournalStyle.IEEE,
            language='english'  # 英文图表
        )
        plotter_available = True

    except ImportError as e:
        print(f"Warning: 未导入论文绘图模块 - {e}")
        print("跳过图表生成，训练继续")
        plotter_available = False
        paper_plotter = None
    except Exception as e:
        plotter_available = False
        paper_plotter = None
        print(f"\nWarning: 绘图器创建失败 - {e}")

    # ============ Training ============
    print(f'总训练轮数: {max_epoch}')
    print(f'总样本数: {dl_train.num_samples}')
    print(f'批次数量: {len(dl_train)}')
    print(f'梯度累积步数: {gradient_accumulation_steps_num}')

    model.train()

    iter_num = breakpoint_num if is_breakpoint else 0
    total_loss = 0
    global_step = 0
    accumulated_steps = 0

    batch_loss_buffer = []  # 用于存储批次损失

    MASK_LOSS_WEIGHT = 1.0  # Mask Loss 的权重 lambda
    # mask_loss_fn = torch.nn.MSELoss()  # 定义损失函数
    mask_loss_fn = SegLoss().to(accelerator.device if accelerator else 'cuda')

    for epoch_num in tqdm(range(max_epoch), desc="训练轮次"):
        # 检查是否早停
        if epochs_no_improve >= early_stop_patience:
            print(f"\n早停触发: 连续 {early_stop_patience} 个epoch验证损失未改善")
            break

        # batch循环
        epoch_loss = 0
        batch_count = 0

        for batch in tqdm(dl_train, desc=f"Epoch {epoch_num + 1}", total=len(dl_train), leave=False):
            if batch is None:
                continue

            with accelerator.accumulate(model):  # 梯度累积上下文管理器
                try:
                    inputs = prepare_smolvlm_inputs(processor, batch)

                    # device = "cuda" if torch.cuda.is_available() else "cpu"
                    inputs = {k: v.to(accelerator.device) for k, v in inputs.items()}

                    output = model(**inputs)
                    loss = output.loss

                    # Mask-Guided Attention Loss
                    if USE_MASK and 'masks' in batch:
                        try:
                            # 获取 Adapter 实例
                            adapter = getattr(model, 'medical_adapter', None)
                            if adapter is None and hasattr(model, 'module'):
                                adapter = getattr(model.module, 'medical_adapter', None)

                            if adapter is not None and getattr(adapter, 'last_attn_map', None) is not None:
                                attn_map = adapter.last_attn_map

                                # 获取 Ground Truth Mask
                                gt_masks = batch['masks'].to(device=accelerator.device, dtype=attn_map.dtype)

                                if gt_masks.dim() == 3:
                                    gt_masks = gt_masks.unsqueeze(1)

                                batch_size = gt_masks.shape[0]
                                total_maps = attn_map.shape[0]

                                if total_maps % batch_size == 0:
                                    num_crops = total_maps // batch_size

                                    # 重塑维度
                                    attn_map_reshaped = attn_map.view(
                                        batch_size, num_crops, 1, attn_map.shape[2], attn_map.shape[3]
                                    )

                                    attn_map_global = attn_map_reshaped[:, -1, :, :, :]

                                    target_size = gt_masks.shape[-2:]

                                    # 上采样
                                    attn_map_upsampled = F.interpolate(
                                        attn_map_global,
                                        size=target_size,
                                        mode='bilinear',
                                        align_corners=False
                                    )

                                    gt_masks_norm = gt_masks.clone()
                                    if gt_masks_norm.max() > 1:
                                        gt_masks_norm = gt_masks_norm / 255.0
                                    gt_masks_norm = (gt_masks_norm > 0.5).to(dtype=attn_map_upsampled.dtype)

                                    # 计算辅助损失
                                    if gt_masks_norm.max() == 0:
                                        # 如果是全黑Mask，跳过
                                        m_loss = torch.tensor(0.0, device=accelerator.device)
                                    else:
                                        m_loss = mask_loss_fn(attn_map_upsampled, gt_masks_norm)

                                    # 叠加到总 Loss
                                    loss += MASK_LOSS_WEIGHT * m_loss

                                    # 调试
                                    if iter_num % 16 == 0:
                                        print(f"iter_num: {iter_num}, VQA Loss: {output.loss.item():.4f} | Mask Loss: {m_loss.item():.4f}")

                                    # ====== Debug 代码 ======
                                    if iter_num % 300 == 0:  # 每 300 步保存一次
                                        try:
                                            import torchvision
                                            debug_dir = os.path.join(output_dir, res_dirname, 'debug_masks')
                                            os.makedirs(debug_dir, exist_ok=True)

                                            debug_pred = attn_map_upsampled.detach().float()
                                            debug_gt = gt_masks_norm.detach().float()

                                            debug_pred = torch.clamp(debug_pred, 0.0, 1.0)
                                            debug_gt = torch.clamp(debug_gt, 0.0, 1.0)

                                            comparison_grid = torch.cat([debug_pred, debug_gt], dim=3)

                                            torchvision.utils.save_image(
                                                comparison_grid,
                                                os.path.join(debug_dir,
                                                             f'epoch{epoch_num + 1}_step{global_step}_vis.png'),
                                                nrow=1,
                                                normalize=False,
                                                pad_value=0.5
                                            )
                                            print(f"Debug image saved to {debug_dir}")
                                        except Exception as e:
                                            print(f"Debug image save failed: {e}")

                                else:
                                    print(f"跳过 Mask Loss: Map数量({total_maps}) 与 Batch({batch_size}) 不匹配")

                                # 清理暂存
                                adapter.last_attn_map = None

                        except Exception as e_mask:
                            print(f"Mask Loss 计算失败 (跳过): {e_mask}")
                            # 确保异常发生时也清理显存
                            if adapter is not None: adapter.last_attn_map = None

                    # 反向传播和优化
                    if accelerator is not None:
                        accelerator.backward(loss)
                    else:
                        loss.backward()

                    # 优化器更新
                    optimizer.step()  # 更新模型参数
                    lr_scheduler.step()  # 更新学习率
                    optimizer.zero_grad()  # 清空梯度

                    batch_loss = loss.item()
                    total_loss += batch_loss
                    epoch_loss += batch_loss
                    iter_num += 1
                    batch_count += 1
                    accumulated_steps += 1

                    # 记录批次损失
                    batch_loss_buffer.append(batch_loss)

                except Exception as e:
                    print(f"训练批次失败: {e}")
                    # 遇到异常跳出时，强制清理 Adapter 显存
                    adapter = getattr(model, 'medical_adapter', None)
                    if adapter is None and hasattr(model, 'module'):
                        adapter = getattr(model.module, 'medical_adapter', None)
                    if adapter is not None:
                        adapter.last_attn_map = None

                    torch.cuda.empty_cache()
                    continue

            # 检查是否达到了累积步数
            if accelerator.sync_gradients:
                global_step += 1
                base_lr_val = optimizer.param_groups[0]['lr']

                if len(optimizer.param_groups) > 1:
                    adapter_lr_val = optimizer.param_groups[1]['lr']
                    lr_str = f"LR_Base:{base_lr_val:.2e}, LR_Adapt:{adapter_lr_val:.2e}"
                else:
                    lr_str = f"LR:{base_lr_val:.2e}"

                avg_loss = total_loss / accumulated_steps if accumulated_steps > 0 else 0

                print(f'iter:{iter_num}, Step: {global_step}, Loss:{avg_loss:.4f}, '
                      f'{lr_str}, Epoch:{epoch_num + 1}')

                gate_str = ""
                if use_medical_adapter:
                    adapter = getattr(model, 'medical_adapter', None)
                    if adapter is None and hasattr(model, 'module'):
                        adapter = getattr(model.module, 'medical_adapter', None)

                    if adapter is not None and hasattr(adapter, 'gate'):
                        mean_gate = adapter.gate.mean().item()
                        gate_str = f"Gate:{mean_gate:.8f}"
                    print(gate_str)

                total_loss = 0
                accumulated_steps = 0

            if iter_num % 6000 == 0:
                save_checkpoint(model, save_path, change_params, iter_num)
                if use_medical_adapter:
                    save_adapter_weight(model, save_path, iter_num)

        # 计算epoch平均损失
        if batch_count > 0:
            avg_epoch_loss = epoch_loss / batch_count
            current_lr = optimizer.param_groups[0]['lr']
            current_adapter_lr = None
            if len(optimizer.param_groups) > 1:
                current_adapter_lr = optimizer.param_groups[1]['lr']

            if current_adapter_lr is not None:
                lr_display = f"Base LR: {current_lr:.2e} | Adapter LR: {current_adapter_lr:.2e}"
            else:
                lr_display = f"LR: {current_lr:.2e}"

            print(f'epoch {epoch_num + 1} 完成, 平均损失: {avg_epoch_loss:.4f}, {lr_display}')

            training_history['epochs'].append(epoch_num + 1)
            training_history['train_losses'].append(avg_epoch_loss)
            training_history['learning_rates'].append(current_lr)
            training_history['lr_adapter'].append(current_adapter_lr)  # 存 Adapter LR (或 None)
            training_history['timestamps'].append(time.time())

            training_history['val_losses'].append(None)

            # 保存当前epoch的批次损失
            training_history['batch_losses'].append({
                'epoch': epoch_num + 1,
                'batch_losses': batch_loss_buffer[:1000]  # 限制数量
            })
            batch_loss_buffer = []  # 清空缓冲区

        # 验证
        if (epoch_num + 1) % val_freq == 0:
            val_loss = validate_batch(model, dl_val, processor, accelerator, epoch_num + 1,
                                      USE_MASK=USE_MASK, mask_loss_fn=mask_loss_fn, MASK_LOSS_WEIGHT=MASK_LOSS_WEIGHT)

            # 更新验证损失记录
            training_history['val_losses'][-1] = val_loss  # 替换None为实际值

            # 更新最佳模型
            if val_loss < best_val_loss:
                if best_val_loss == float('inf'):
                    print(f"首次验证! 验证损失: {val_loss:.4f}")
                else:
                    print(f"发现新的最佳模型! 验证损失: {val_loss:.4f} (之前: {best_val_loss:.4f})")

                epochs_no_improve = 0
                best_val_loss = val_loss

                # 保存最佳模型
                save_checkpoint(model, save_path, change_params, iter_num, is_best=True)
                if use_medical_adapter:
                    save_adapter_weight(model, save_path, iter_num, is_best=True)
            else:
                epochs_no_improve += 1
                print(f"验证损失未改善 ({val_loss:.4f} > {best_val_loss:.4f}), "
                      f"连续 {epochs_no_improve}/{early_stop_patience} 个epoch未改善")

        # 每个epoch结束后保存检查点
        save_checkpoint(model, save_path, change_params, iter_num)
        if use_medical_adapter:
            save_adapter_weight(model, save_path, iter_num)

    # 绘制训练曲线
    if plotter_available:
        # 图表输出目录
        paper_figures_dir = os.path.join(output_dir, res_dirname, 'train_figures', 'train_loss', f'{save_name}_{start_time}')
        os.makedirs(paper_figures_dir, exist_ok=True)

        print(f"图表将保存到: {paper_figures_dir}")

        # 更新绘图器的历史数据
        paper_plotter.history = training_history
        paper_plotter.create_publication_ready_figures(output_dir=paper_figures_dir)
    else:
        print("\n注意: 未导入绘图模块，跳过图表生成")

    print("训练完成!")
    print(f"最佳验证损失: {best_val_loss:.4f}")


if __name__ == '__main__':
    check_envs()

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

    model_size = "2.2B"
    # "HuggingFaceTB/SmolVLM-256M-Base"
    # "HuggingFaceTB/SmolVLM2-2.2B-Base"
    model_path = f"HuggingFaceTB/SmolVLM2-{model_size}-Instruct"

    # 自定义缓存路径
    model_name = f'smolvlm-{model_size}-Instruct'

    res_dirname = 'res'

    # 图片路径
    image_path = ''

    USE_LORA = True
    USE_QLORA = False

    max_epoch = 10
    batch_size = 2

    cache_dir = os.path.join(work_dir, 'models', 'pretrained_cache', model_name)
    print(f'cache_dir = {cache_dir}')

    save_dir = os.path.join(output_dir, 'models', 'pretrained_cache', model_name)
    os.makedirs(save_dir, exist_ok=True)

    datasets = ['VQA-RAD', 'Slake', 'MIMIC']
    dataset_name = datasets[1]

    use_medical_adapter = False
    USE_MASK = False

    is_breakpoint = False
    breakpoint_num = 0

    train(work_dir=work_dir, output_dir=output_dir, model_path=model_path, model_name=model_name, cache_dir=cache_dir,
          save_dir=save_dir, res_dirname=res_dirname, image_path=image_path, USE_LORA=USE_LORA, USE_QLORA=USE_QLORA,
          max_epoch=max_epoch, batch_size=batch_size, dataset_name=dataset_name, use_medical_adapter=use_medical_adapter,
          USE_MASK=USE_MASK, is_breakpoint=is_breakpoint, breakpoint_num=breakpoint_num)
    try:
        from evaluate_smolvlm import evaluate_for_vqa

        evaluate_for_vqa(work_dir=work_dir, output_dir=output_dir, model_path=model_path, model_name=model_name,
                         cache_dir=cache_dir, save_dir=save_dir, res_dirname=res_dirname, USE_QLORA=USE_QLORA,
                         use_medical_adapter=use_medical_adapter, dataset_name=dataset_name)
    except ImportError as e:
        print(f"Warning: 评估模块导入失败 - {e}")
    except Exception as e:
        print(f"\nWarning: 评估模块创建失败 - {e}")
