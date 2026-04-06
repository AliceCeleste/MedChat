import os
from model_load import model_loading

class ModelAnalyzer:
    def __init__(self, model):
        self.model = model
        self.param_info = []
        self._collect_param_info()

    def _collect_param_info(self):
        """收集所有参数信息"""
        for name, param in self.model.named_parameters():
            self.param_info.append({
                'name': name,
                'shape': tuple(param.shape),
                'numel': param.numel(),
                'dtype': str(param.dtype),
                'requires_grad': param.requires_grad,
                'module_type': self._get_module_type(name)
            })

    def _get_module_type(self, param_name):
        """根据参数名推断模块类型"""
        name_parts = param_name.split('.')
        if len(name_parts) >= 2:
            # 通常最后一部分是weight/bias，前一部分是模块类型
            module_name = name_parts[-2]
            return module_name
        return "unknown"

    def print_summary(self):
        """打印汇总信息"""
        print("=" * 60)
        print("模型分析报告")

        total_params = sum(info['numel'] for info in self.param_info)
        trainable_params = sum(info['numel'] for info in self.param_info if info['requires_grad'])

        print(f"总参数: {total_params:,}")
        print(f"可训练参数: {trainable_params:,} ({trainable_params / total_params:.2%})")
        print(f"冻结参数: {total_params - trainable_params:,} ({(total_params - trainable_params) / total_params:.2%})")
        print("-" * 60)

    def analyze_by_module_type(self):
        """按模块类型分析参数分布"""
        module_stats = {}

        for info in self.param_info:
            module_type = info['module_type']
            if module_type not in module_stats:
                module_stats[module_type] = {
                    'count': 0,
                    'total_params': 0,
                    'trainable_params': 0
                }

            module_stats[module_type]['count'] += 1
            module_stats[module_type]['total_params'] += info['numel']
            if info['requires_grad']:
                module_stats[module_type]['trainable_params'] += info['numel']

        print("\n按模块类型统计:")
        print(f"{'模块类型':<15} {'参数张量数':>10} {'总参数':>15} {'可训练参数':>15} {'比例':>10}")
        print("-" * 70)

        for module_type, stats in sorted(module_stats.items()):
            ratio = stats['trainable_params'] / stats['total_params'] if stats['total_params'] > 0 else 0
            print(
                f"{module_type:<15} {stats['count']:>10} {stats['total_params']:>15,} {stats['trainable_params']:>15,} {ratio:>9.1%}")

    def find_patterns(self, pattern):
        """查找特定模式的参数"""
        print(f"\n查找包含 '{pattern}' 的参数:")
        found = []
        for info in self.param_info:
            if pattern in info['name']:
                found.append(info)

        if found:
            for info in found[:10]:  # 只显示前10个
                print(f"  {info['name']} {info['shape']} ({info['numel']:,} params)")
            if len(found) > 10:
                print(f"  ... 还有 {len(found) - 10} 个")
        else:
            print("  未找到匹配的参数")

        return found


if __name__ == '__main__':
    model_size = "2.2B"
    model_path = f"HuggingFaceTB/SmolVLM-{model_size}-Instruct"
    cache_dir = os.path.join('models', 'pretrained_cache', f'smolvlm-{model_size}-Instruct')
    print(f'cache_dir = {cache_dir}')
    save_dir = cache_dir
    processor, model = model_loading(model_path, cache_dir, save_dir)

    print("\n=== ModelAnalyzer ===")
    analyzer = ModelAnalyzer(model)
    analyzer.print_summary()
    analyzer.analyze_by_module_type()

    # 查找特定模式
    analyzer.find_patterns("attention")
    analyzer.find_patterns("fc")  # 查找全连接层