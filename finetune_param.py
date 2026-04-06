import torch
import re
import os


class TrainableParam:
    def __init__(self, model):
        self.model = model
        self.param_info = []
        self._collect_param_info()
        self._setup_config()

    def _get_module_domain(self, param_name):
        """精准判断参数属于视觉端、语言端、投影层还是适配器"""
        name_lower = param_name.lower()

        # 识别多模态投影层 (Vision-Language Projector)
        if any(k in name_lower for k in ['projector', 'proj_mlp', 'multi_modal_projector', 'connector']):
            return 'projector'
        # 识别视觉编码器
        elif any(k in name_lower for k in ['vision_model', 'vpm', 'vit', 'vision_encoder']):
            return 'vision'
        # 识别适配器
        elif 'adapter' in name_lower:
            return 'adapter'
        # 默认归属为语言模型 (LLM)
        else:
            return 'language'

    def _get_module_type(self, param_name):
        """提取最内层的真实模块名，过滤纯数字和权重后缀"""
        parts = param_name.split('.')
        # 过滤掉权重后缀和纯数字层级索引，提取最内层的真实模块名
        valid_parts = [p for p in parts if not p.isdigit() and p not in ['weight', 'bias']]
        if valid_parts:
            return valid_parts[-1]
        return "unknown"

    def _extract_layer_num(self, param_name):
        """从参数名中提取层号"""
        # 尝试不同的模式来提取层号
        patterns = [
            r'\.layer_(\d+)\.',  # .layer_0.
            r'\.layers\.(\d+)\.',  # .layers.0.
            r'\.h\.(\d+)\.',  # .h.0.
            r'\.encoder\.layer\.(\d+)\.',  # .encoder.layer.0.
            r'\.block\.(\d+)\.',  # .block.0.
        ]

        for pattern in patterns:
            match = re.search(pattern, param_name)
            if match:
                try:
                    return int(match.group(1))
                except ValueError:
                    pass

        # 如果没找到明确的层号，返回-1
        return -1

    def _collect_param_info(self):
        """收集所有参数信息，并打上 domain 标签"""
        for name, param in self.model.named_parameters():
            self.param_info.append({
                'name': name,
                'param': param,
                'shape': param.shape,
                'numel': param.numel(),
                'module_type': self._get_module_type(name),
                'layer_num': self._extract_layer_num(name),
                'domain': self._get_module_domain(name)  # 归属域
            })

    def _setup_config(self):
        """基于实际模型结构设置配置"""
        print("分析模型结构，自动设置训练配置...")
        self.domains = {'vision': 0, 'language': 0, 'projector': 0, 'adapter': 0}

        for info in self.param_info:
            domain = info['domain']
            if domain in self.domains:
                self.domains[domain] += 1

        print(f"发现 {self.domains['adapter']} 个适配器相关参数 (Adapter)")
        print(f"发现 {self.domains['projector']} 个多模态投影层参数 (Projector)")
        print(f"发现 {self.domains['vision']} 个视觉编码器参数 (Vision)")
        print(f"发现 {self.domains['language']} 个语言模型参数 (Language)")

    def print_model_summary(self):
        """打印模型参数摘要（按 Domain 和 Layer 解耦展示）"""
        print("\n" + "=" * 62)
        print("模型结构与层数摘要 (Domain-Aware)")

        # 提取 Vision 和 LLM 的最大层数
        vision_layers = [i['layer_num'] for i in self.param_info if i['domain'] == 'vision' and i['layer_num'] != -1]
        llm_layers = [i['layer_num'] for i in self.param_info if i['domain'] == 'language' and i['layer_num'] != -1]

        max_v_layer = max(vision_layers) if vision_layers else -1
        max_l_layer = max(llm_layers) if llm_layers else -1

        print(f"- 视觉编码器 (Vision) 最大层数: {max_v_layer}")
        print(f"- 语言模型 (Language) 最大层数: {max_l_layer}")

        # 按层统计
        layer_stats = {}
        for info in self.param_info:
            layer_num = info['layer_num']
            if layer_num not in layer_stats:
                layer_stats[layer_num] = {'count': 0, 'params': 0}
            layer_stats[layer_num]['count'] += 1
            layer_stats[layer_num]['params'] += info['numel']

        # 打印层统计
        print("\n按层统计:")
        print(f"{'层号':<10}  {'张量/模块数':>10}  {'总参数量':>15}")
        print("-" * 45)
        for layer_num in sorted(layer_stats.keys()):
            if layer_num != -1:
                stats = layer_stats[layer_num]
                print(f"{layer_num:<10}  {stats['count']:>11}  {stats['params']:>18,}")

        # 按模块类型统计
        module_stats = {}
        for info in self.param_info:
            module_type = info['module_type']
            if module_type not in module_stats:
                module_stats[module_type] = {'count': 0, 'params': 0}
            module_stats[module_type]['count'] += 1
            module_stats[module_type]['params'] += info['numel']

        print("\n按模块类型统计:")
        print(f"{'模块类型 (Module Type)':<28}  {'张量/模块数':>10}  {'总参数量':>15}")
        print("-" * 62)

        for module_type in sorted(module_stats.keys()):
            stats = module_stats[module_type]
            # 稍微截断可能过长的名字，确保表格对齐不会被破坏
            display_name = str(module_type)[:26]
            # 参数量加入千位分隔符，增加宽度确保对齐
            print(f"{display_name:<28}  {stats['count']:>11}  {stats['params']:>18,}")

    def set_trainable_weights(self, config, use_peft=False):
        """
        根据传入的 ModelTrainConfig 对象设置可训练参数
        实现 Vision 和 Language 的完全独立控制
        """

        change_params = []

        if use_peft:
            # PEFT模式下，参数已由LoRA/QLoRA管理
            # 直接返回当前可训练的参数名
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    change_params.append(name)
            print(f"PEFT模式: {len(change_params)} 个可训练参数")
            return change_params

        # 统一先冻结所有参数
        for param in self.model.parameters():
            param.requires_grad = False

        # 定义要训练的基础模块关键字
        modules_to_train = []
        if config.train_adapter:
            modules_to_train.extend(['adapter', 'lora', 'prefix', 'prompt'])
        if config.train_projector:
            modules_to_train.extend(['proj_mlp', 'projector', 'proj'])
        if config.train_attention:
            modules_to_train.extend(['q_proj', 'k_proj', 'v_proj', 'o_proj', 'query', 'key', 'value'])
        if config.train_mlp:
            modules_to_train.extend(['fc1', 'fc2', 'gate_proj', 'up_proj', 'down_proj', 'dense'])
        if config.train_embeddings:
            modules_to_train.extend(['embed', 'token', 'patch_embedding'])
        if config.train_norm:
            modules_to_train.extend(['norm', 'layernorm'])

        # 提前计算两端的最大层数 (O(N) 性能优化)
        vision_layers = [info['layer_num'] for info in self.param_info if
                         info['domain'] == 'vision' and info['layer_num'] != -1]
        llm_layers = [info['layer_num'] for info in self.param_info if
                      info['domain'] == 'language' and info['layer_num'] != -1]
        max_vision_layer = max(vision_layers) if vision_layers else -1
        max_llm_layer = max(llm_layers) if llm_layers else -1

        # 解冻匹配的参数
        for info in self.param_info:
            name = info['name']
            param = info['param']
            layer_num = info['layer_num']
            domain = info['domain']
            name_lower = name.lower()

            # 检查当前模块是否在允许训练的列表中
            should_train = any(module in name_lower for module in modules_to_train)

            # 如果是视觉域的参数，且配置不允许训练视觉层，则强制跳过
            if domain == 'vision' and not config.train_vision:
                should_train = False

            if should_train:
                # 检查层号条件
                if layer_num != -1:
                    # ==== 独立控制：视觉编码器 ====
                    if domain == 'vision':
                        if config.vision_exclude_layers and (
                                config.vision_exclude_layers[0] <= layer_num <= config.vision_exclude_layers[1]):
                            continue
                        if config.vision_train_last_n_layers is not None and max_vision_layer != -1:
                            if layer_num <= max_vision_layer - config.vision_train_last_n_layers:
                                continue

                    # ==== 独立控制：语言模型 ====
                    elif domain == 'language':
                        if config.llm_exclude_layers and (
                                config.llm_exclude_layers[0] <= layer_num <= config.llm_exclude_layers[1]):
                            continue
                        if config.llm_train_last_n_layers is not None and max_llm_layer != -1:
                            if layer_num <= max_llm_layer - config.llm_train_last_n_layers:
                                continue

                # 解冻参数
                param.requires_grad = True
                change_params.append(name)

        # 确保分类头总是训练 (通常在 language 域)
        print("\n确保 LM Head 可训练...")
        for info in self.param_info:
            name = info['name']
            param = info['param']
            if any(keyword in name.lower() for keyword in ['classifier', 'lm_head', 'head']):
                if not param.requires_grad:
                    param.requires_grad = True
                    change_params.append(name)
                    print(f"  已解冻输出层: {name}")

        # 打印统计信息
        total_params = sum(info['numel'] for info in self.param_info)
        trainable_params = sum(info['numel'] for info in self.param_info if info['param'].requires_grad)

        print(f"\n训练参数统计:")
        print(f"  总参数: {total_params:,}")
        print(f"  可训练参数: {trainable_params:,} ({trainable_params / total_params:.2%})")
        print(f"  冻结参数: {total_params - trainable_params:,} ({1 - trainable_params / total_params:.2%})")
        print(f"  可训练参数张量数量: {len(change_params)}")

        return change_params

    def get_trainable_param_config(self):
        """生成可训练参数配置的字典表示"""
        trainable_params = []
        for info in self.param_info:
            if info['param'].requires_grad:
                trainable_params.append({
                    'name': info['name'],
                    'shape': list(info['shape']),  # 转为 list 以便 JSON 序列化
                    'numel': info['numel'],
                    'layer_num': info['layer_num'],
                    'module_type': info['module_type'],
                    'domain': info['domain']  # 记录它属于哪个塔
                })

        return {
            'total_params': sum(info['numel'] for info in self.param_info),
            'trainable_params': sum(info['numel'] for info in self.param_info if info['param'].requires_grad),
            'trainable_param_count': len(trainable_params),
            'trainable_params_list': trainable_params
        }


class ModelTrainConfig:
    """支持视觉与语言独立控制的训练配置类"""

    def __init__(self):
        # 基础配置
        self.train_adapter = True
        self.train_projector = True  # 多模态投影层
        self.train_vision = True  # 是否允许训练视觉编码器
        self.train_attention = True
        self.train_mlp = True
        self.train_embeddings = False
        self.train_norm = False

        # 核心解耦：独立层控制
        self.vision_exclude_layers = None  # 例如: (0, 10) 冻结前11层视觉特征
        self.vision_train_last_n_layers = 2  # 只微调视觉最后的2层

        self.llm_exclude_layers = None
        self.llm_train_last_n_layers = 4  # 只微调语言模型最后4层

        # 超参数配置
        self.learning_rate = 1e-4
        self.weight_decay = 0.01
        self.batch_size = 8

    def to_dict(self):
        return self.__dict__.copy()

    def from_dict(self, config_dict):
        """从字典加载配置"""
        for key, value in config_dict.items():
            if hasattr(self, key):
                setattr(self, key, value)


def save_train_config(config, filename):
    """保存训练配置到文件"""
    import json
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(config.to_dict(), f, ensure_ascii=False, indent=2)
    print(f"训练配置已保存到: {filename}")


def load_train_config(filename):
    """从文件加载训练配置"""
    import json
    with open(filename, 'r', encoding='utf-8') as f:
        config_dict = json.load(f)

    config = ModelTrainConfig()
    config.from_dict(config_dict)
    print(f"训练配置已从 {filename} 加载")
    return config


if __name__ == '__main__':

    from model_load import model_loading
    # 加载模型
    model_size = "2.2B"
    model_path = f"HuggingFaceTB/SmolVLM-{model_size}-Instruct"
    cache_dir = os.path.join('models', 'pretrained_cache', f'smolvlm-{model_size}-Instruct')
    save_dir = cache_dir

    print(f'加载模型: {model_path}')
    processor, model = model_loading(model_path, cache_dir, save_dir)

    # 初始化参数管理器
    trainable_param = TrainableParam(model)

    # 打印模型摘要
    trainable_param.print_model_summary()

    # 创建训练配置
    config = ModelTrainConfig()
    config.train_adapter = True
    config.train_projector = True  # 解冻投影层，打通模态

    # 针对 Vision 层：假设只微调最后 2 层以捕获专业图像特征
    config.train_vision = True
    config.vision_exclude_layers = None
    config.vision_train_last_n_layers = 2

    # 针对 LLM 层：假设微调最后 4 层以适应特定的文本输出格式
    config.llm_exclude_layers = None
    config.llm_train_last_n_layers = 4

    # 保存配置
    config_file = os.path.join('res', 'config', 'train_config.json')
    os.makedirs(os.path.dirname(config_file), exist_ok=True)
    save_train_config(config, config_file)

    # 设置可训练参数
    print("\n" + "=" * 60)
    print("设置可训练参数...")

    trainable_names = trainable_param.set_trainable_weights(config=config, use_peft=False)

    # 获取配置信息
    param_config = trainable_param.get_trainable_param_config()
    print(f"\n可训练参数总数: {param_config['trainable_param_count']}")
    print(f"可训练参数比例: {param_config['trainable_params']}/{param_config['total_params']} = "
          f"{param_config['trainable_params'] / param_config['total_params']:.2%}")

    # 创建优化器，只优化需要梯度的参数
    optimizer_params = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = torch.optim.AdamW(optimizer_params,
                                  lr=config.learning_rate,
                                  weight_decay=config.weight_decay)

    print(f"\n优化器已创建，优化 {len(trainable_names)} 个参数")
    print(f"学习率: {config.learning_rate}, 权重衰减: {config.weight_decay}")

