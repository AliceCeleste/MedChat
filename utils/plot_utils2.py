
import matplotlib.pyplot as plt
import matplotlib
import matplotlib.font_manager as font_manager
import numpy as np
import pandas as pd
import json
import os
import logging
from typing import Dict, List, Optional
from enum import Enum

# 屏蔽 fontTools 的详细日志
logging.getLogger('fontTools.subset').setLevel(logging.WARNING)
# 屏蔽 Matplotlib 找不到字体的警告
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)

# 期刊预设样式枚举
class JournalStyle(Enum):
    IEEE = "ieee"
    SPRINGER = "springer"
    ELSEVIER = "elsevier"
    NATURE = "nature"
    SCIENCE = "science"
    PLOS_ONE = "plos_one"
    CUSTOM = "custom"


class PaperPlotter:
    """
    SCI论文专用绘图器
    符合学术出版标准
    """

    STYLE_CONFIGS = {
        JournalStyle.IEEE: {
            'font.size': 9,
            'axes.titlesize': 10,
            'axes.labelsize': 9,
            'xtick.labelsize': 8,
            'ytick.labelsize': 8,
            'legend.fontsize': 8,
            'figure.titlesize': 11,
            'lines.linewidth': 1.5,
            'lines.markersize': 4,
            'axes.linewidth': 0.8,
            'grid.linewidth': 0.4,
            'savefig.dpi': 600,
            'savefig.bbox': 'tight',
            'savefig.pad_inches': 0.05,
        },
        JournalStyle.SPRINGER: {
            'font.size': 8,
            'axes.titlesize': 9,
            'axes.labelsize': 8,
            'xtick.labelsize': 7,
            'ytick.labelsize': 7,
            'legend.fontsize': 7,
            'figure.titlesize': 10,
            'lines.linewidth': 1.2,
            'lines.markersize': 3.5,
            'axes.linewidth': 0.6,
            'grid.linewidth': 0.3,
            'savefig.dpi': 600,
        },
        JournalStyle.ELSEVIER: {
            'font.size': 9,
            'axes.titlesize': 10,
            'axes.labelsize': 9,
            'xtick.labelsize': 8,
            'ytick.labelsize': 8,
            'legend.fontsize': 8,
            'figure.titlesize': 11,
            'lines.linewidth': 1.5,
            'lines.markersize': 4,
            'axes.linewidth': 0.8,
            'grid.linewidth': 0.4,
            'savefig.dpi': 600,
        },
        JournalStyle.NATURE: {
            'font.size': 7,
            'axes.titlesize': 8,
            'axes.labelsize': 7,
            'xtick.labelsize': 6,
            'ytick.labelsize': 6,
            'legend.fontsize': 6,
            'figure.titlesize': 9,
            'lines.linewidth': 1.0,
            'lines.markersize': 3,
            'axes.linewidth': 0.5,
            'grid.linewidth': 0.2,
            'savefig.dpi': 600,
        },
        # 默认样式
        JournalStyle.CUSTOM: {
            'font.size': 9,
            'axes.titlesize': 10,
            'axes.labelsize': 9,
            'xtick.labelsize': 8,
            'ytick.labelsize': 8,
            'legend.fontsize': 8,
            'figure.titlesize': 11,
            'lines.linewidth': 1.5,
            'lines.markersize': 4,
            'axes.linewidth': 0.8,
            'grid.linewidth': 0.4,
            'savefig.dpi': 600,
            'savefig.bbox': 'tight',
            'savefig.pad_inches': 0.05,
        }
    }

    def __init__(self, journal_style: JournalStyle = JournalStyle.IEEE,
                 language: str = 'english'):
        """
        初始化论文绘图器
        """
        self.journal_style = journal_style
        self.language = language

        # 数据存储
        self.history = None
        self.figures = {}

        # 初始化样式
        self._setup_paper_style()

    def _setup_paper_style(self):
        """根据期刊要求统一设置 matplotlib 样式"""

        # 1. 基础设置：确保文本可编辑 (Type 42 fonts)
        matplotlib.rcParams['pdf.fonttype'] = 42
        matplotlib.rcParams['ps.fonttype'] = 42

        # 2. 字体设置 (调用重构后的字体处理函数)
        self._setup_fonts()

        # 3. 加载期刊特定配置
        # 获取配置，如果未找到则使用 IEEE 作为默认
        config = self.STYLE_CONFIGS.get(self.journal_style, self.STYLE_CONFIGS[JournalStyle.IEEE])

        # 核心：一次性更新所有参数
        matplotlib.rcParams.update(config)

        print(f"已设置 {self.journal_style.value.upper()} 期刊绘图样式")


    def _setup_fonts(self):
        """智能设置字体，优先查找 SCI 常用字体，失败则回退"""
        if self.language == 'english':
            # 优先顺序：Times New Roman -> Liberation Serif (Linux常见替代) -> DejaVu Serif -> 任意 Serif
            preferred_fonts = ['Times New Roman', 'Times', 'Liberation Serif', 'DejaVu Serif']

            found_font = None
            for font in preferred_fonts:
                try:
                    # 检查系统中是否有该字体
                    if font_manager.findfont(font_manager.FontProperties(family=font)) != font_manager.findfont(''):
                        found_font = font
                        break
                except:
                    continue

            if found_font:
                matplotlib.rcParams['font.family'] = 'serif'
                matplotlib.rcParams['font.serif'] = [found_font]
            else:
                # 使用默认 serif
                matplotlib.rcParams['font.family'] = 'serif'
        else:
            # 中文环境处理 (略作简化，原理相同)
            matplotlib.rcParams['font.family'] = 'sans-serif'
            # 这里可以添加更多中文系统的动态检测逻辑

    def load_history(self, filepath: str) -> Dict:
        """加载训练历史"""
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                self.history = json.load(f)
            return self.history
        except Exception as e:
            print(f"加载失败: {e}")
            return None

    def create_single_column_figure(self, width_cm: float = 8.6,
                                    height_cm: Optional[float] = None,
                                    aspect_ratio: float = 0.618):
        """
        创建单栏图

        参数:
            width_cm: 宽度（厘米），默认为单栏标准宽度
            height_cm: 高度（厘米），如为None则按黄金比例计算
            aspect_ratio: 宽高比（当height_cm为None时使用）

        返回:
            (fig, ax) 元组
        """
        # 转换为英寸（matplotlib使用英寸）
        width_inch = width_cm / 2.54

        if height_cm is None:
            height_inch = width_inch * aspect_ratio
        else:
            height_inch = height_cm / 2.54

        fig, ax = plt.subplots(figsize=(width_inch, height_inch))
        return fig, ax

    def create_double_column_figure(self, width_cm: float = 17.8,
                                    height_cm: Optional[float] = None,
                                    aspect_ratio: float = 0.5):
        """
        创建双栏图

        参数:
            width_cm: 宽度（厘米），默认为双栏标准宽度
            height_cm: 高度（厘米），如为None则按比例计算
            aspect_ratio: 宽高比

        返回:
            (fig, ax) 元组
        """
        width_inch = width_cm / 2.54

        if height_cm is None:
            height_inch = width_inch * aspect_ratio
        else:
            height_inch = height_cm / 2.54

        fig, ax = plt.subplots(figsize=(width_inch, height_inch))
        return fig, ax

    def plot_training_curves(self, save_path: Optional[str] = None,
                             fig_width_cm: float = 8.6,
                             show_legend: bool = True,
                             show_grid: bool = True):
        """
        绘制SCI论文质量的训练曲线

        参数:
            save_path: 保存路径
            fig_width_cm: 图宽度（厘米）
            show_legend: 是否显示图例
            show_grid: 是否显示网格
        """
        if self.history is None:
            print("错误: 没有数据")
            return

        # 创建单栏图
        fig, ax = self.create_single_column_figure(width_cm=fig_width_cm)

        epochs = self.history['epochs']
        train_loss = self.history['train_losses']

        # 绘制训练损失
        line_train, = ax.plot(epochs, train_loss,
                              color='#9467bd',
                              linewidth=matplotlib.rcParams['lines.linewidth'],
                              label='Training loss')

        # 绘制验证损失（如果存在）
        if 'val_losses' in self.history and not all(v is None for v in self.history['val_losses']):
            val_loss = [v if v is not None else np.nan for v in self.history['val_losses']]
            valid_indices = [i for i, v in enumerate(val_loss) if not np.isnan(v)]

            if valid_indices:
                valid_epochs = [epochs[i] for i in valid_indices]
                valid_loss = [val_loss[i] for i in valid_indices]

                line_val, = ax.plot(valid_epochs, valid_loss,
                                    color='#ff7f0e',
                                    linewidth=matplotlib.rcParams['lines.linewidth'],
                                    label='Validation loss')

        # 设置坐标轴
        ax.set_xlabel('Epoch', fontweight='normal')
        ax.set_ylabel('Loss', fontweight='normal')
        ax.ticklabel_format(axis='y', style='sci', scilimits=(-2, 2))

        # 设置网格
        if show_grid:
            ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)

        # 设置图例
        if show_legend:
            ax.legend(loc='upper right', frameon=True, fancybox=False,
                      framealpha=0.9, edgecolor='black')

        # 自动调整刻度，避免过于密集
        self._adjust_ticks(ax, epochs)

        # 紧凑布局
        plt.tight_layout(pad=0.5)

        # 保存
        if save_path:
            self._save_figure(fig, save_path)
            print(f"训练曲线已保存: {save_path}")

        return fig, ax

    def plot_comparison_curves(self, histories: Dict[str, Dict],
                               metric: str = 'train_losses',
                               save_path: Optional[str] = None,
                               fig_width_cm: float = 17.8):
        """
        绘制多模型对比曲线（适合双栏）

        参数:
            histories: 字典 {模型名: 历史数据}
            metric: 要对比的指标
            save_path: 保存路径
            fig_width_cm: 图宽度
        """
        # 创建双栏图
        fig, ax = self.create_double_column_figure(width_cm=fig_width_cm, aspect_ratio=0.4)

        # 颜色循环（Set2色板，颜色友好）
        colors = ['#66c2a5', '#fc8d62', '#8da0cb', '#e78ac3', '#a6d854', '#ffd92f']

        for idx, (model_name, history) in enumerate(histories.items()):
            if metric in history and 'epochs' in history:
                epochs = history['epochs']
                values = history[metric]

                # 过滤None值
                valid_indices = [i for i, v in enumerate(values) if v is not None]
                if valid_indices:
                    valid_epochs = [epochs[i] for i in valid_indices]
                    valid_values = [values[i] for i in valid_indices]

                    color = colors[idx % len(colors)]
                    line_style = '-' if idx < 3 else '--'  # 前3个用实线，后面用虚线

                    ax.plot(valid_epochs, valid_values,
                            color=color,
                            linestyle=line_style,
                            linewidth=matplotlib.rcParams['lines.linewidth'],
                            label=model_name)

        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss' if 'loss' in metric else metric)
        ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)

        # 图例放在外部
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.15),
                  ncol=2, frameon=True, fancybox=False, framealpha=0.9)

        plt.tight_layout(pad=0.5)

        if save_path:
            self._save_figure(fig, save_path)
            print(f"对比曲线已保存: {save_path}")

        return fig, ax

    def plot_training_curves_with_inset(self, save_path: Optional[str] = None):
        """绘制带插图的训练曲线"""
        if self.history is None: return

        fig, ax = self.create_single_column_figure(width_cm=8.6)

        epochs = self.history['epochs']
        train_loss = self.history['train_losses']

        # 主图
        ax.plot(epochs, train_loss, color='#1f77b4', linewidth=1.5, label='Training loss')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)
        ax.legend(loc='upper right')

        # 创建插图（放大最后10个epoch）
        if len(epochs) > 10:
            inset_ax = ax.inset_axes([0.6, 0.2, 0.35, 0.35])  # [x, y, width, height]

            last_n = min(10, len(epochs))
            inset_ax.plot(epochs[-last_n:], train_loss[-last_n:], color='#1f77b4', linewidth=1.5)
            inset_ax.set_title('Last 10 epochs', fontsize=7)
            inset_ax.set_xlabel('Epoch', fontsize=6)
            inset_ax.set_ylabel('Loss', fontsize=6)
            inset_ax.grid(True, linestyle='--', linewidth=0.3, alpha=0.5)
            inset_ax.tick_params(labelsize=6)

        plt.tight_layout(pad=0.5)

        if save_path:
            self._save_figure(fig, save_path)

        return fig, ax

    def create_training_summary_figure(self, save_path: Optional[str] = None):
        """创建训练摘要图"""
        if self.history is None: return

        # 创建双栏图
        fig = plt.figure(figsize=(17.8 / 2.54, 10 / 2.54))
        epochs = self.history['epochs']
        train_loss = self.history['train_losses']

        # 子图1：训练损失
        ax1 = plt.subplot(2, 3, 1)
        ax1.plot(epochs, train_loss, color='#1f77b4')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Train Loss')
        ax1.grid(True, linestyle='--', alpha=0.7)

        # 子图2：验证损失
        ax2 = plt.subplot(2, 3, 2)
        if 'val_losses' in self.history:
            val_loss = [v if v is not None else np.nan for v in self.history['val_losses']]
            valid_indices = [i for i, v in enumerate(val_loss) if not np.isnan(v)]
            if valid_indices:
                valid_epochs = [epochs[i] for i in valid_indices]
                valid_loss = [val_loss[i] for i in valid_indices]
                ax2.plot(valid_epochs, valid_loss, color='#d62728', linewidth=1.5)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Val Loss')
        ax2.grid(True, linestyle='--', alpha=0.7)

        # 子图3：学习率
        ax3 = plt.subplot(2, 3, 3)
        has_lr_plot = False

        # 绘制基础学习率
        if 'learning_rates' in self.history:
            lr_base = [v if v is not None else np.nan for v in self.history['learning_rates']]
            # 绿色实线
            ax3.plot(epochs, lr_base, color='#2ca02c', label='Base LR')
            has_lr_plot = True


        # 绘制 Adapter 学习率
        if 'lr_adapter' in self.history:
            lr_adapt = self.history['lr_adapter']
            # 必须过滤 None (因为训练代码在未启用 Adapter 时填充了 None)
            valid_indices = [i for i, v in enumerate(lr_adapt) if v is not None]

            if valid_indices:
                valid_epochs = [epochs[i] for i in valid_indices]
                valid_vals = [lr_adapt[i] for i in valid_indices]

                # 红色虚线
                ax3.plot(valid_epochs, valid_vals, color='#d62728', linewidth=1.5, linestyle='--',
                         label='Adapter LR')
                has_lr_plot = True

        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Learning Rate')
        ax3.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)
        # 使用科学计数法
        ax3.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
        # 只有画了线才显示图例
        if has_lr_plot:
            ax3.legend(fontsize=6, loc='best')

        # 子图4：损失对数图
        ax4 = plt.subplot(2, 3, 4)
        ax4.semilogy(epochs, train_loss, color='#1f77b4', linewidth=1.5)
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('Training Loss (log)')
        ax4.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)

        # 子图5：损失变化率
        ax5 = plt.subplot(2, 3, 5)
        if len(train_loss) > 1:
            loss_diff = np.diff(train_loss)
            colors_diff = ['green' if x < 0 else 'red' for x in loss_diff]
            ax5.bar(range(1, len(train_loss)), loss_diff, color=colors_diff, width=0.8)
            ax5.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
            ax5.set_xlabel('Epoch')
            ax5.set_ylabel('Loss Change')

        # 子图6：移动平均
        ax6 = plt.subplot(2, 3, 6)
        if len(train_loss) > 5:
            window = min(5, len(train_loss) // 4)
            moving_avg = pd.Series(train_loss).rolling(window=window, center=True).mean()
            ax6.plot(epochs, train_loss, color='#1f77b4', linewidth=0.5, alpha=0.5, label='Original')
            ax6.plot(epochs, moving_avg, color='#ff7f0e', linewidth=1.5, label=f'MA (window={window})')
            ax6.set_xlabel('Epoch')
            ax6.set_ylabel('MA Loss')
            ax6.legend(fontsize=6)

        plt.tight_layout(pad=0.5)

        if save_path:
            self._save_figure(fig, save_path)

        return fig

    def _adjust_ticks(self, ax, epochs):
        """智能调整刻度"""
        n_epochs = len(epochs)

        if n_epochs > 20:
            # 每5个epoch显示一个刻度
            tick_step = max(1, n_epochs // 10)
            ticks = epochs[::tick_step]
            if epochs[-1] not in ticks:
                ticks = list(ticks) + [epochs[-1]]
            ax.set_xticks(ticks)
        elif n_epochs > 50:
            # 每10个epoch显示一个刻度
            tick_step = max(1, n_epochs // 20)
            ax.set_xticks(epochs[::tick_step])

    def _save_figure(self, fig, save_path: str, formats: List[str] = None):
        """
        保存图形到多种格式

        参数:
            fig: matplotlib图形对象
            save_path: 基础保存路径（不包含扩展名）
            formats: 格式列表，如 ['pdf', 'png', 'eps']
        """
        if formats is None:
            formats = ['pdf', 'png']
        base_path = os.path.splitext(save_path)[0]

        for fmt in formats:
            save_args = {
                'format': fmt,
                'bbox_inches': 'tight',
                'pad_inches': 0.05,
                'dpi': 600
            }
            if fmt == 'pdf':
                save_args['transparent'] = False

            try:
                fig.savefig(f"{base_path}.{fmt}", **save_args)
            except Exception as e:
                print(f"保存 {fmt} 格式失败: {e}")

        print(f"图形已保存: {base_path}")

    def create_publication_ready_figures(self, output_dir: str = "paper_figures"):
        """生成全套论文用图"""
        os.makedirs(output_dir, exist_ok=True)

        print("生成SCI论文用图...")

        # 1. 单栏训练曲线
        fig1, _ = self.plot_training_curves(save_path=os.path.join(output_dir, "fig1_training_curves"))
        plt.close(fig1) # 显式关闭以释放内存

        # 2. 带插图的训练曲线
        fig2, _ = self.plot_training_curves_with_inset(save_path=os.path.join(output_dir, "fig2_training_curves_inset"))
        plt.close(fig2)

        # 3. 训练摘要图
        fig3 = self.create_training_summary_figure(save_path=os.path.join(output_dir, "fig3_training_summary"))
        plt.close(fig3)

        print(f"论文用图已生成到: {output_dir}")


def create_paper_quality_plot_demo():
    """
    创建论文质量图表示例 (Demo)
    """
    print("=" * 70)
    print("生成SCI论文质量图表示例")
    print("=" * 70)

    # 创建示例数据
    epochs = list(range(1, 51))
    train_loss = [2.0 * (0.95 ** e) + np.random.normal(0, 0.02) for e in epochs]
    val_loss = [2.1 * (0.96 ** e) + np.random.normal(0, 0.03) for e in epochs]

    # 模拟余弦退火学习率
    learning_rates = []
    for e in epochs:
        if e <= 5:  # warmup
            lr = 1e-4 * (e / 5)
        else:
            progress = (e - 5) / (50 - 5)
            lr = 1e-4 * (0.5 * (1 + np.cos(np.pi * progress)))
        learning_rates.append(lr)

    sample_history = {
        'epochs': epochs,
        'train_losses': train_loss,
        'val_losses': val_loss,
        'learning_rates': learning_rates
    }

    # 测试不同期刊样式
    journals = [JournalStyle.IEEE, JournalStyle.SPRINGER, JournalStyle.ELSEVIER]

    for journal in journals:
        print(f"\n生成 {journal.value.upper()} 样式图像...")

        plotter = PaperPlotter(journal_style=journal)
        plotter.history = sample_history

        # 创建输出目录
        output_dir = f"paper_figures_demo_{journal.value}"
        os.makedirs(output_dir, exist_ok=True)

        # 生成图像
        fig_path = os.path.join(output_dir, f"training_curves_{journal.value}")
        plotter.plot_training_curves(save_path=fig_path)

        # 生成摘要图
        summary_path = os.path.join(output_dir, f"training_summary_{journal.value}")
        plotter.create_training_summary_figure(save_path=summary_path)

    plt.close('all')

    print("示例生成完成！")

if __name__ == "__main__":

    # plotter = PaperPlotter(journal_style=JournalStyle.IEEE)
    #
    # plotter.load_history("E:/Learning/models/MedicalChat/res/smolvlm_finetune/results_0114/training_history/smolvlm_finetune/training_history_epoch_final.json")
    #
    # plotter.create_publication_ready_figures(output_dir="paper_figures")

    create_paper_quality_plot_demo()
