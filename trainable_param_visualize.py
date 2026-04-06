"""
可训练参数可视化模块
"""

import numpy as np
import json
import os
from typing import Dict, List, Tuple, Optional, Any, Union
from dataclasses import dataclass, field
import warnings

try:
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    from matplotlib.colors import Normalize
    from matplotlib import gridspec

    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    warnings.warn("matplotlib未安装，无法生成图表。请安装: pip install matplotlib")


@dataclass
class ParameterInfo:
    """参数信息数据类（优化：简化不必要的字段）"""
    name: str
    shape: Tuple[int, ...]
    numel: int
    requires_grad: bool
    layer_num: int = -1
    module_type: str = "unknown"


@dataclass
class VisualizationConfig:
    """
    SCI期刊专用可视化配置
    优化：专注于发表质量，去除不必要的装饰性元素
    """
    # 核心配置
    dpi: int = 600  # SCI标准：600 DPI
    save_formats: List[str] = field(default_factory=lambda: ["pdf", "png"])  # 支持多种格式

    # 尺寸配置（英寸）
    # 期刊标准：单栏宽度 ~3.3-3.5英寸，双栏宽度 ~7英寸
    single_column_width: float = 3.54  # Nature标准：9cm
    double_column_width: float = 7.25  # Nature双栏标准

    # 字体配置（使用标准字体，避免自定义字体问题）
    font_family: str = "Arial"  # SCI期刊常用字体
    title_fontsize: int = 9  # 标题字体大小
    label_fontsize: int = 8  # 坐标轴标签字体大小
    tick_fontsize: int = 7  # 刻度标签字体大小
    legend_fontsize: int = 7  # 图例字体大小

    # 颜色配置（色盲友好，黑白印刷兼容）
    color_trainable: str = "#1f77b4"  # 标准蓝色（色盲友好）
    color_frozen: str = "#7f7f7f"  # 中性灰（黑白印刷清晰）

    # 热力图颜色映射（使用viridis，色盲友好且感知均匀）
    heatmap_colormap: str = "viridis"

    # 线条和标记配置
    linewidth: float = 1.0
    marker_size: float = 6.0
    capsize: float = 2.0  # 误差棒帽大小

    # 图例和布局
    legend_frame: bool = False  # 无框线图例（期刊风格）
    tight_layout: bool = True  # 紧凑布局

    # 优化功能配置
    show_statistics: bool = True  # 显示统计显著性
    show_error_bars: bool = False  # 默认不显示误差棒
    use_scientific_notation: bool = True  # 科学计数法

    # 格式特定配置
    pdf_dpi: int = 600  # PDF使用高DPI（实际上PDF是矢量图，DPI影响栅格化元素）
    png_dpi: int = 300  # PNG使用较低DPI（300 DPI对多数场景足够）

    def __post_init__(self):
        """初始化后处理，确保save_formats是列表"""
        if isinstance(self.save_formats, str):
            self.save_formats = [self.save_formats]

    def get_figsize(self, columns: int = 1) -> Tuple[float, float]:
        """获取适合期刊的图形尺寸"""
        if columns == 1:
            width = self.single_column_width
        else:
            width = self.double_column_width
        # 黄金比例高度
        height = width * 0.618  # 黄金比例
        return (width, height)


class ParameterStatistics:
    """参数统计计算器（SCI优化版）"""

    def __init__(self, param_infos: List[ParameterInfo]):
        """
        初始化统计器
        """
        self.param_infos = param_infos
        self._layer_stats = None
        self._module_stats = None

    @property
    def layer_stats(self) -> Dict[int, Dict[str, Any]]:
        """按层统计信息"""
        if self._layer_stats is None:
            self._layer_stats = self._compute_layer_statistics()
        return self._layer_stats

    @property
    def module_stats(self) -> Dict[str, Dict[str, Any]]:
        """按模块类型统计信息"""
        if self._module_stats is None:
            self._module_stats = self._compute_module_statistics()
        return self._module_stats

    def _compute_layer_statistics(self) -> Dict[int, Dict[str, Any]]:
        """计算按层统计信息（优化：简化数据结构）"""
        layer_stats = {}

        for info in self.param_infos:
            layer = info.layer_num
            if layer == -1:
                continue

            if layer not in layer_stats:
                layer_stats[layer] = {
                    'total_params': 0,
                    'trainable_params': 0,
                    'trainable_ratio': 0.0
                }

            stats = layer_stats[layer]
            stats['total_params'] += info.numel
            if info.requires_grad:
                stats['trainable_params'] += info.numel

        # 计算比例
        for layer, stats in layer_stats.items():
            if stats['total_params'] > 0:
                stats['trainable_ratio'] = stats['trainable_params'] / stats['total_params']

        return layer_stats

    def _compute_module_statistics(self) -> Dict[str, Dict[str, Any]]:
        """计算按模块类型统计信息"""
        module_stats = {}

        for info in self.param_infos:
            module_type = info.module_type

            if module_type not in module_stats:
                module_stats[module_type] = {
                    'total_params': 0,
                    'trainable_params': 0,
                    'trainable_ratio': 0.0
                }

            stats = module_stats[module_type]
            stats['total_params'] += info.numel
            if info.requires_grad:
                stats['trainable_params'] += info.numel

        # 计算比例
        for module_type, stats in module_stats.items():
            if stats['total_params'] > 0:
                stats['trainable_ratio'] = stats['trainable_params'] / stats['total_params']

        return module_stats

    def get_summary(self) -> Dict[str, Any]:
        """获取总体统计摘要（优化：更简洁）"""
        total_params = sum(info.numel for info in self.param_infos)
        trainable_params = sum(info.numel for info in self.param_infos if info.requires_grad)
        frozen_params = total_params - trainable_params

        return {
            'total_params': total_params,
            'trainable_params': trainable_params,
            'frozen_params': frozen_params,
            'trainable_ratio': trainable_params / total_params if total_params > 0 else 0.0,
            'parameter_count': len(self.param_infos),
            'layer_count': len(self.layer_stats)
        }

    def export_statistics(self, filename: str) -> Dict[str, Any]:
        """导出统计信息到文件（优化：更结构化的数据）"""
        summary = self.get_summary()

        data = {
            'model_name': 'Model',  # 可通过参数传递
            'summary': summary,
            'layers': {
                layer: {
                    'trainable_ratio': stats['trainable_ratio'],
                    'trainable_params': stats['trainable_params'],
                    'total_params': stats['total_params']
                }
                for layer, stats in self.layer_stats.items()
            },
            'modules': {
                module: {
                    'trainable_ratio': stats['trainable_ratio'],
                    'trainable_params': stats['trainable_params'],
                    'total_params': stats['total_params']
                }
                for module, stats in self.module_stats.items()
            }
        }

        # 确保目录存在
        os.makedirs(os.path.dirname(os.path.abspath(filename)), exist_ok=True)

        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2, default=str)

        print(f"统计信息已导出到: {filename}")
        return data


class SciParameterVisualizer:
    """
    SCI期刊专用参数可视化器
    优化：专注于高质量、可发表的图表
    """

    def __init__(self,
                 param_infos: List[ParameterInfo],
                 model_name: str = "Model",
                 config: Optional[VisualizationConfig] = None):
        """
        初始化SCI可视化器
        """
        self.param_infos = param_infos
        self.model_name = model_name
        self.config = config or VisualizationConfig()
        self.statistics = ParameterStatistics(param_infos)

        # 设置matplotlib为SCI出版风格
        if MATPLOTLIB_AVAILABLE:
            self._setup_sci_style()

    def _setup_sci_style(self):
        """设置SCI期刊风格的matplotlib配置"""
        plt.rcParams.update({
            'figure.dpi': self.config.dpi,
            'savefig.dpi': self.config.dpi,
            'font.family': self.config.font_family,
            'font.size': self.config.label_fontsize,
            'axes.titlesize': self.config.title_fontsize,
            'axes.labelsize': self.config.label_fontsize,
            'xtick.labelsize': self.config.tick_fontsize,
            'ytick.labelsize': self.config.tick_fontsize,
            'legend.fontsize': self.config.legend_fontsize,
            'legend.frameon': self.config.legend_frame,
            'lines.linewidth': self.config.linewidth,
            'lines.markersize': self.config.marker_size,
            'errorbar.capsize': self.config.capsize,
            'figure.autolayout': self.config.tight_layout,
            'axes.spines.top': False,  # 期刊风格：不显示顶部边框
            'axes.spines.right': False,  # 期刊风格：不显示右侧边框
            'axes.grid': False,  # 期刊风格：无网格（除非必要）
        })

    def create_layer_heatmap(self,
                             output_file: Optional[str] = None,
                             columns: int = 1) -> Optional[plt.Figure]:
        """
        创建SCI期刊质量的层热力图

        Args:
            output_file: 输出文件路径
            columns: 1为单栏，2为双栏

        Returns:
            matplotlib Figure对象
        """
        if not MATPLOTLIB_AVAILABLE:
            print("错误: matplotlib不可用，无法创建热力图")
            return None

        layer_stats = self.statistics.layer_stats
        if not layer_stats:
            print("警告: 没有分层参数信息")
            return None

        # 准备数据
        layers = sorted(layer_stats.keys())
        trainable_ratios = [layer_stats[l]['trainable_ratio'] for l in layers]

        # 创建图形（期刊尺寸）
        figsize = self.config.get_figsize(columns)
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize,
                                       gridspec_kw={'height_ratios': [2, 1]})

        # 1. 热力图
        heatmap_data = np.array(trainable_ratios).reshape(1, -1)
        cmap = plt.colormaps.get_cmap(self.config.heatmap_colormap)

        im = ax1.imshow(heatmap_data, aspect='auto', cmap=cmap,
                        norm=Normalize(vmin=0, vmax=1),
                        extent=[0, len(layers), 0, 1])

        # 设置热力图坐标轴
        ax1.set_xlabel('Layer index', fontsize=self.config.label_fontsize)
        ax1.set_ylabel('Trainable ratio', fontsize=self.config.label_fontsize)
        ax1.set_yticks([0.5])
        ax1.set_yticklabels([''])
        ax1.set_xticks(range(len(layers)))

        # 优化刻度标签（避免拥挤）
        if len(layers) > 20:
            step = max(1, len(layers) // 10)
            ax1.set_xticks(range(0, len(layers), step))
            ax1.set_xticklabels([layers[i] for i in range(0, len(layers), step)])
        else:
            ax1.set_xticklabels([str(l) for l in layers])

        # 添加颜色条
        cbar = fig.colorbar(im, ax=ax1, orientation='vertical',
                            shrink=0.8, pad=0.02)
        cbar.set_label('Trainable ratio', fontsize=self.config.label_fontsize)

        # 2. 堆叠柱状图（显示每层参数构成）
        trainable_params = [layer_stats[l]['trainable_params'] for l in layers]
        frozen_params = [layer_stats[l]['total_params'] -
                         layer_stats[l]['trainable_params'] for l in layers]

        x = np.arange(len(layers))
        width = 0.6

        ax2.bar(x, frozen_params, width,
                label='Frozen parameters',
                color=self.config.color_frozen,
                edgecolor='black', linewidth=0.5)
        ax2.bar(x, trainable_params, width,
                bottom=frozen_params,
                label='Trainable parameters',
                color=self.config.color_trainable,
                edgecolor='black', linewidth=0.5)

        ax2.set_xlabel('Layer index', fontsize=self.config.label_fontsize)
        ax2.set_ylabel('Parameters', fontsize=self.config.label_fontsize)
        ax2.set_xticks(x)

        # 优化x轴标签
        if len(layers) > 20:
            step = max(1, len(layers) // 10)
            ax2.set_xticks(x[::step])
            ax2.set_xticklabels([layers[i] for i in range(0, len(layers), step)])
        else:
            ax2.set_xticklabels([str(l) for l in layers])

        # 使用科学计数法显示大数字
        if self.config.use_scientific_notation:
            ax2.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))

        # 添加图例
        ax2.legend(loc='upper right', frameon=False)

        # 添加子图标签（期刊标准：a, b, c...）
        self._add_panel_labels(fig, ['a', 'b'])

        # 保存图像
        if output_file:
            self._save_figure(fig, output_file, "layer heatmap")

        return fig

    def create_module_comparison(self,
                                 output_file: Optional[str] = None,
                                 columns: int = 1) -> Optional[plt.Figure]:
        """
        创建模块比较图（SCI期刊质量）
        """
        if not MATPLOTLIB_AVAILABLE:
            print("错误: matplotlib不可用，无法创建模块比较图")
            return None

        module_stats = self.statistics.module_stats
        if not module_stats:
            print("警告: 没有模块类型信息")
            return None

        # 准备数据
        modules = []
        trainable_ratios = []
        trainable_counts = []
        total_counts = []

        for module_type, stats in sorted(module_stats.items()):
            if stats['total_params'] > 0:
                modules.append(module_type)
                trainable_ratios.append(stats['trainable_ratio'])
                trainable_counts.append(stats['trainable_params'])
                total_counts.append(stats['total_params'])

        # 限制显示的模块数量
        if len(modules) > 10:
            print(f"信息: 模块数量过多({len(modules)})，只显示前10个")
            # 按总参数排序
            module_data = list(zip(modules, trainable_ratios, trainable_counts, total_counts))
            module_data.sort(key=lambda x: x[3], reverse=True)
            modules, trainable_ratios, trainable_counts, total_counts = zip(*module_data[:10])

        # 创建图形
        figsize = self.config.get_figsize(columns)
        fig, ax = plt.subplots(figsize=figsize)

        # 创建柱状图
        x = np.arange(len(modules))
        width = 0.35

        # 总参数柱状图
        bars_total = ax.bar(x - width / 2, total_counts, width,
                            color=self.config.color_frozen,
                            alpha=0.7, label='Total parameters')

        # 可训练参数柱状图
        bars_trainable = ax.bar(x + width / 2, trainable_counts, width,
                                color=self.config.color_trainable,
                                alpha=0.7, label='Trainable parameters')

        # 设置坐标轴
        ax.set_xlabel('Module type', fontsize=self.config.label_fontsize)
        ax.set_ylabel('Number of parameters', fontsize=self.config.label_fontsize)
        ax.set_xticks(x)

        # 旋转x轴标签（避免重叠）
        ax.set_xticklabels(modules, rotation=45, ha='right')

        # 使用科学计数法
        if self.config.use_scientific_notation:
            ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))

        # 添加图例
        ax.legend(loc='upper right', frameon=True)
        fig.tight_layout()  # 自动调整子图参数

        # 添加统计显著性标记（可选）
        if self.config.show_statistics:
            self._add_statistical_annotations(ax, modules, trainable_ratios)

        # 保存图像
        if output_file:
            self._save_figure(fig, output_file, "module comparison")

        return fig

    def create_module_comparison_normalized(self,
                                            output_file: Optional[str] = None,
                                            columns: int = 1) -> Optional[plt.Figure]:
        """
        创建归一化的模块比较图（堆叠柱状图）
        """
        if not MATPLOTLIB_AVAILABLE:
            print("错误: matplotlib不可用，无法创建模块比较图")
            return None

        module_stats = self.statistics.module_stats
        if not module_stats:
            print("警告: 没有模块类型信息")
            return None

        # 准备数据
        modules = []
        trainable_ratios = []
        trainable_counts = []
        total_counts = []

        for module_type, stats in sorted(module_stats.items()):
            if stats['total_params'] > 0:
                modules.append(module_type)
                trainable_ratios.append(stats['trainable_ratio'])
                trainable_counts.append(stats['trainable_params'])
                total_counts.append(stats['total_params'])

        # 限制显示的模块数量
        if len(modules) > 10:
            print(f"信息: 模块数量过多({len(modules)})，只显示前10个")
            # 按总参数排序
            module_data = list(zip(modules, trainable_ratios, trainable_counts, total_counts))
            module_data.sort(key=lambda x: x[3], reverse=True)
            modules, trainable_ratios, trainable_counts, total_counts = zip(*module_data[:10])

        # 创建图形（单图版本）
        figsize = self.config.get_figsize(columns)
        fig, ax = plt.subplots(figsize=figsize)

        # 归一化处理
        trainable_percentages = [t / total * 100 if total > 0 else 0
                                 for t, total in zip(trainable_counts, total_counts)]
        non_trainable_percentages = [100 - p for p in trainable_percentages]

        # 创建堆叠柱状图
        x = np.arange(len(modules))
        width = 0.7

        bars_trainable = ax.bar(x, trainable_percentages, width,
                                color=self.config.color_trainable,
                                alpha=0.8, label='Trainable parameters')

        bars_non_trainable = ax.bar(x, non_trainable_percentages, width,
                                    bottom=trainable_percentages,
                                    color=self.config.color_frozen,
                                    alpha=0.8, label='Non-trainable parameters')

        # 设置坐标轴
        ax.set_xlabel('Module type', fontsize=self.config.label_fontsize)
        ax.set_ylabel('Parameter Percentage (%)', fontsize=self.config.label_fontsize)
        ax.set_xticks(x)
        ax.set_xticklabels(modules, rotation=45, ha='right')
        ax.set_ylim(0, 100)

        # 添加百分比标签
        for i, (train_pct, non_train_pct) in enumerate(zip(trainable_percentages, non_trainable_percentages)):
            if train_pct > 5:
                ax.text(x[i], train_pct / 2, f'{train_pct:.1f}%',
                        ha='center', va='center', fontsize=8, color='white', fontweight='bold')
            if non_train_pct > 5:
                ax.text(x[i], train_pct + non_train_pct / 2, f'{non_train_pct:.1f}%',
                        ha='center', va='center', fontsize=8, color='white', fontweight='bold')

        # 添加图例
        ax.legend(loc='upper right', frameon=True)

        # 设置标题
        ax.set_title('Module Parameter Distribution (Normalized)', fontsize=self.config.title_fontsize)

        plt.tight_layout()

        # 保存图像
        if output_file:
            self._save_figure(fig, output_file, "module comparison normalized")

        return fig

    def create_summary_figure(self,
                              output_file: Optional[str] = None,
                              columns: int = 2) -> Optional[plt.Figure]:
        """
        创建综合总结图（适合双栏显示）
        """
        if not MATPLOTLIB_AVAILABLE:
            print("错误: matplotlib不可用，无法创建总结图")
            return None

        # 准备数据
        summary = self.statistics.get_summary()
        layer_stats = self.statistics.layer_stats
        module_stats = self.statistics.module_stats

        # 创建图形（双栏尺寸）
        figsize = self.config.get_figsize(columns)
        fig, axes = plt.subplots(2, 2, figsize=figsize)

        # 1. 全局参数分布饼图
        ax1 = axes[0, 0]
        labels = ['Trainable', 'Frozen']
        sizes = [summary['trainable_params'], summary['frozen_params']]
        colors = [self.config.color_trainable, self.config.color_frozen]

        wedges, texts, autotexts = ax1.pie(sizes, labels=labels, colors=colors,
                                           autopct='%1.1f%%', startangle=90)

        # 美化饼图
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
            autotext.set_fontsize(8)

        ax1.set_title(f'Total parameters: {self._format_number(summary["total_params"])}')

        # 2. 层可训练比例趋势图
        ax2 = axes[0, 1]
        layers = sorted(layer_stats.keys())
        trainable_ratios = [layer_stats[l]['trainable_ratio'] for l in layers]

        ax2.plot(layers, trainable_ratios,
                 marker='o', markersize=4, linewidth=1.5,
                 color=self.config.color_trainable)

        ax2.set_xlabel('Layer index')
        ax2.set_ylabel('Trainable ratio')
        ax2.set_ylim(0, 1)
        ax2.grid(True, alpha=0.3)

        # 3. 模块类型堆叠柱状图
        ax3 = axes[1, 0]

        # 准备数据
        modules = []
        trainable_counts = []
        frozen_counts = []

        for module_type, stats in sorted(module_stats.items()):
            if stats['total_params'] > 0:
                modules.append(module_type)
                trainable_counts.append(stats['trainable_params'])
                frozen_counts.append(stats['total_params'] - stats['trainable_params'])

        # 限制显示数量
        if len(modules) > 8:
            modules = modules[:8]
            trainable_counts = trainable_counts[:8]
            frozen_counts = frozen_counts[:8]

        x = np.arange(len(modules))
        width = 0.6

        ax3.bar(x, frozen_counts, width, label='Frozen', color=self.config.color_frozen)
        ax3.bar(x, trainable_counts, width, bottom=frozen_counts,
                label='Trainable', color=self.config.color_trainable)

        ax3.set_xlabel('Module type')
        ax3.set_ylabel('Parameters')
        ax3.set_xticks(x)
        ax3.set_xticklabels(modules, rotation=45, ha='right')
        ax3.legend(frameon=False)
        ax3.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))

        # 4. 训练配置摘要
        ax4 = axes[1, 1]
        ax4.axis('off')

        summary_text = (
            f"Model: {self.model_name}\n"
            f"Total parameters: {self._format_number(summary['total_params'])}\n"
            f"Trainable parameters: {self._format_number(summary['trainable_params'])}\n"
            f"Trainable ratio: {summary['trainable_ratio']:.2%}\n"
            f"Number of layers: {summary['layer_count']}\n"
            f"Parameter tensors: {summary['parameter_count']}"
        )

        ax4.text(0.1, 0.5, summary_text, transform=ax4.transAxes,
                 fontsize=8, verticalalignment='center',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        # 添加子图标签
        self._add_panel_labels(fig, ['a', 'b', 'c', 'd'])

        plt.tight_layout()

        # 保存图像
        if output_file:
            self._save_figure(fig, output_file, "summary figure")

        return fig

    def create_publication_report(self,
                                  output_dir: str = "publication_figures") -> Dict[str, List[str]]:
        """
        创建完整的SCI发表报告

        返回:
            包含生成文件路径的字典
        """
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)

        output_files = {}

        # 1. 导出统计信息
        stats_file = os.path.join(output_dir, f"{self.model_name}_statistics.json")
        self.statistics.export_statistics(stats_file)
        output_files['statistics'] = stats_file

        # 2. 生成图表
        if MATPLOTLIB_AVAILABLE:
            # 单栏热力图
            heatmap_file = os.path.join(output_dir, f"{self.model_name}_heatmap_single")
            fig = self.create_layer_heatmap(columns=1)
            if fig:
                saved = self._save_figure(fig, heatmap_file, "单栏热力图")
                output_files['heatmap_single'] = saved
                plt.close(fig)  # 关闭图形以释放内存

            # 双栏热力图
            heatmap_double_file = os.path.join(output_dir,
                                               f"{self.model_name}_heatmap_double")
            fig = self.create_layer_heatmap(columns=2)
            if fig:
                saved = self._save_figure(fig, heatmap_double_file, "双栏热力图")
                output_files['heatmap_double'] = saved
                plt.close(fig)

            # 模块比较图
            module_file = os.path.join(output_dir, f"{self.model_name}_modules")
            fig = self.create_module_comparison(columns=1)
            if fig:
                saved = self._save_figure(fig, module_file, "模块比较图")
                output_files['module_comparison'] = saved
                plt.close(fig)

            module_file_nomal = os.path.join(output_dir, f"{self.model_name}_modules_nomal")
            fig = self.create_module_comparison_normalized(columns=2)
            if fig:
                saved = self._save_figure(fig, module_file_nomal, "模块比较图")
                output_files['module_comparison_nomal'] = saved
                plt.close(fig)

            # 综合总结图
            summary_file = os.path.join(output_dir, f"{self.model_name}_summary")
            fig = self.create_summary_figure(columns=2)
            if fig:
                saved = self._save_figure(fig, summary_file, "综合总结图")
                output_files['summary'] = saved
                plt.close(fig)

        print(f"\n报告已生成到目录: {output_dir}")
        for file_type, file_paths in output_files.items():
            if isinstance(file_paths, list):
                for file_path in file_paths:
                    print(f"  {file_type}: {os.path.basename(file_path)}")
            else:
                # 如果是单个字符串
                print(f"  {file_type}: {os.path.basename(str(file_paths))}")

        return output_files

    def _add_panel_labels(self, fig, labels):
        """添加子图标签（期刊标准）"""
        for ax, label in zip(fig.axes, labels):
            # 在左上角添加标签
            ax.text(-0.15, 1.05, f'({label})', transform=ax.transAxes,
                    fontsize=10, fontweight='bold', va='top')

    def _add_statistical_annotations(self, ax, modules, ratios):
        """添加统计显著性标记"""
        # 在实际应用中，这里可以添加统计检验结果
        # 例如：* p < 0.05, ** p < 0.01, *** p < 0.001
        pass

    def _save_figure(self, fig, filename: str, description: str):
        """保存图形为多种格式（期刊质量标准）"""
        # 确保目录存在
        os.makedirs(os.path.dirname(os.path.abspath(filename)), exist_ok=True)

        saved_files = []

        for fmt in self.config.save_formats:
            # 构建完整文件名
            if "." in os.path.basename(filename):
                # 如果已有扩展名，替换它
                name_without_ext = os.path.splitext(filename)[0]
                filename = f"{name_without_ext}.{fmt}"
            else:
                # 如果没有扩展名，直接添加
                filename = f"{filename}.{fmt}"

            # 为不同格式设置不同的DPI
            save_dpi = self.config.dpi
            if fmt.lower() == "png":
                save_dpi = self.config.png_dpi
            elif fmt.lower() == "pdf":
                save_dpi = self.config.pdf_dpi

            try:
                # 保存图形
                if fmt.lower() == "pdf":
                    # PDF格式：使用特定设置
                    fig.savefig(filename, dpi=save_dpi,
                                bbox_inches='tight', pad_inches=0.05,
                                format='pdf', metadata={'Creator': 'ParameterVisualizer'})
                elif fmt.lower() == "png":
                    # PNG格式：使用透明背景，更高DPI
                    fig.savefig(filename, dpi=save_dpi,
                                bbox_inches='tight', pad_inches=0.05,
                                format='png', transparent=True)
                elif fmt.lower() == "svg":
                    # SVG格式：矢量图
                    fig.savefig(filename, dpi=save_dpi,
                                bbox_inches='tight', pad_inches=0.05,
                                format='svg')
                else:
                    # 其他格式
                    fig.savefig(filename, dpi=save_dpi,
                                bbox_inches='tight', pad_inches=0.05,
                                format=fmt)

                saved_files.append(filename)
                print(f"  {fmt.upper()}格式: {os.path.basename(filename)}")

            except Exception as e:
                print(f"  警告: 无法保存为{fmt}格式: {e}")

        print(f"{description}已保存 ({len(saved_files)}个文件)")
        return saved_files

    def _format_number(self, num: int) -> str:
        """格式化大数字显示"""
        if num >= 1e9:
            return f"{num / 1e9:.2f}B"
        elif num >= 1e6:
            return f"{num / 1e6:.2f}M"
        elif num >= 1e3:
            return f"{num / 1e3:.2f}K"
        else:
            return str(num)


def convert_from_trainable_param(trainable_param) -> List[ParameterInfo]:
    """
    从TrainableParam对象转换参数信息
    """
    param_infos = []

    for info in trainable_param.param_info:
        param_info = ParameterInfo(
            name=info['name'],
            shape=info['shape'],
            numel=info['numel'],
            requires_grad=info['param'].requires_grad,
            layer_num=info['layer_num'],
            module_type=info['module_type']
        )
        param_infos.append(param_info)

    return param_infos


def create_visualizer(trainable_param,
                          model_name: str = "Model",
                          config: Optional[VisualizationConfig] = None) -> SciParameterVisualizer:
    """
    从TrainableParam对象创建可视化器
    """
    param_infos = convert_from_trainable_param(trainable_param)
    return SciParameterVisualizer(param_infos, model_name, config)

