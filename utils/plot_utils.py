"""
plot_utils.py - 训练可视化工具

功能：
1. 加载训练历史数据
2. 绘制训练曲线
3. 生成可视化报告
4. 提供测试示例
"""

import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import pandas as pd
import json
import os
import glob
from typing import Dict, List, Optional, Tuple
import seaborn as sns
from datetime import datetime

# 设置matplotlib中文字体和样式
def setup_plot_style(style='default', font_size=12):
    """
    设置绘图样式

    参数:
        style: 样式名称 ('default', 'seaborn', 'dark')
        font_size: 字体大小
    """
    if style == 'seaborn':
        plt.style.use('seaborn-v0_8-darkgrid')
        sns.set_palette("husl")
    elif style == 'dark':
        plt.style.use('dark_background')
    else:
        plt.style.use('default')

    # 设置中文字体
    try:
        font_paths = [
            '/System/Library/Fonts/PingFang.ttc',  # macOS
            '/usr/share/fonts/truetype/msttcorefonts/Arial.ttf',  # Linux
            'C:/Windows/Fonts/simhei.ttf',  # Windows
        ]

        for font_path in font_paths:
            if os.path.exists(font_path):
                matplotlib.font_manager.fontManager.addfont(font_path)
                font_name = matplotlib.font_manager.FontProperties(fname=font_path).get_name()
                matplotlib.rcParams['font.sans-serif'] = [font_name]
                break
    except:
        print("警告: 中文字体设置失败，使用默认字体")

    matplotlib.rcParams['axes.unicode_minus'] = False
    matplotlib.rcParams['font.size'] = font_size
    matplotlib.rcParams['figure.dpi'] = 150
    matplotlib.rcParams['savefig.dpi'] = 300


class TrainingVisualizer:
    """
    训练可视化类
    用于加载训练历史并生成图表
    """

    def __init__(self, history_dir: str = None, style: str = 'seaborn'):
        """
        初始化可视化器

        参数:
            history_dir: 训练历史文件目录
            style: 绘图样式
        """
        setup_plot_style(style)
        self.history_dir = history_dir
        self.history = None
        self.df = None

        if history_dir:
            self.load_latest_history()

    def load_history(self, filepath: str) -> Dict:
        """
        从JSON文件加载训练历史

        参数:
            filepath: JSON文件路径

        返回:
            训练历史字典
        """
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                history = json.load(f)

            print(f"成功加载训练历史: {filepath}")
            print(f"数据包含 {len(history.get('epochs', []))} 个epoch")

            self.history = history

            # 转换为DataFrame用于分析
            if 'epochs' in history:
                data = {
                    'epoch': history['epochs'],
                    'train_loss': history.get('train_losses', []),
                    'val_loss': history.get('val_losses', []),
                    'learning_rate': history.get('learning_rates', [])
                }
                self.df = pd.DataFrame(data)

            return history

        except Exception as e:
            print(f"加载训练历史失败: {e}")
            return None

    def load_latest_history(self, pattern: str = "training_history_epoch_*.json") -> Dict:
        """
        加载目录中最新的训练历史文件

        参数:
            pattern: 文件匹配模式

        返回:
            训练历史字典
        """
        if not self.history_dir:
            print("错误: 未指定历史文件目录")
            return None

        # 查找所有历史文件
        files = glob.glob(os.path.join(self.history_dir, pattern))
        if not files:
            print(f"未找到历史文件: {os.path.join(self.history_dir, pattern)}")
            return None

        # 按修改时间排序，获取最新的文件
        latest_file = max(files, key=os.path.getmtime)
        print(f"找到最新历史文件: {latest_file}")

        return self.load_history(latest_file)

    def plot_loss_curves(self, save_path: Optional[str] = None,
                         figsize: Tuple[int, int] = (12, 8)):
        """
        绘制训练和验证损失曲线

        参数:
            save_path: 保存路径（如果为None则显示）
            figsize: 图形大小
        """
        if self.df is None or self.df.empty:
            print("错误: 没有可用的训练历史数据")
            return

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, sharex=True)

        # 1. 绘制损失曲线
        epochs = self.df['epoch']
        train_loss = self.df['train_loss']

        ax1.plot(epochs, train_loss, 'b-', linewidth=2, marker='o',
                markersize=5, label='训练损失')

        # 如果有验证损失，也绘制
        if 'val_loss' in self.df.columns and not self.df['val_loss'].isna().all():
            val_loss = self.df['val_loss'].dropna()
            val_epochs = self.df.loc[~self.df['val_loss'].isna(), 'epoch']

            if len(val_loss) > 0:
                ax1.plot(val_epochs, val_loss, 'r-', linewidth=2, marker='s',
                        markersize=5, label='验证损失')

                # 标记最佳验证损失
                best_idx = val_loss.idxmin()
                best_epoch = val_epochs.iloc[best_idx]
                best_loss = val_loss.iloc[best_idx]

                ax1.plot(best_epoch, best_loss, 'g*', markersize=15,
                        label=f'最佳验证损失\nEpoch {best_epoch}: {best_loss:.4f}')

        ax1.set_ylabel('损失值', fontsize=12)
        ax1.set_title('训练损失曲线', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc='upper right')

        # 2. 绘制学习率曲线
        if 'learning_rate' in self.df.columns and not self.df['learning_rate'].isna().all():
            lr = self.df['learning_rate'].dropna()
            lr_epochs = self.df.loc[~self.df['learning_rate'].isna(), 'epoch']

            ax2.plot(lr_epochs, lr, 'g-', linewidth=2, marker='^',
                    markersize=5, label='学习率')
            ax2.set_ylabel('学习率', fontsize=12)
            ax2.set_xlabel('训练轮次 (Epoch)', fontsize=12)
            ax2.grid(True, alpha=0.3)
            ax2.legend(loc='upper right')

        # 3. 添加统计信息
        stats_text = f"""
                训练统计:
                - 总Epoch数: {len(epochs)}
                - 最终训练损失: {train_loss.iloc[-1]:.4f}
                - 最小训练损失: {train_loss.min():.4f} (Epoch {train_loss.idxmin()})
                """

        if 'val_loss' in self.df.columns and not self.df['val_loss'].isna().all():
            stats_text += f"- 最佳验证损失: {best_loss:.4f} (Epoch {best_epoch})"

        fig.text(0.02, 0.02, stats_text, fontsize=10,
                verticalalignment='bottom',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"损失曲线已保存到: {save_path}")
        else:
            plt.show()

        plt.close()

    def plot_training_summary(self, save_path: Optional[str] = None):
        """
        绘制训练摘要图表（多子图）
        """
        if self.df is None or self.df.empty:
            print("错误: 没有可用的训练历史数据")
            return

        fig = plt.figure(figsize=(15, 10))

        # 1. 损失曲线（主图）
        ax1 = plt.subplot(2, 2, 1)
        epochs = self.df['epoch']
        train_loss = self.df['train_loss']

        ax1.plot(epochs, train_loss, 'b-', linewidth=2, label='训练损失')

        if 'val_loss' in self.df.columns and not self.df['val_loss'].isna().all():
            val_loss = self.df['val_loss'].dropna()
            val_epochs = self.df.loc[~self.df['val_loss'].isna(), 'epoch']
            ax1.plot(val_epochs, val_loss, 'r-', linewidth=2, label='验证损失')

        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('训练损失曲线')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. 学习率变化
        ax2 = plt.subplot(2, 2, 2)
        if 'learning_rate' in self.df.columns:
            lr = self.df['learning_rate'].dropna()
            lr_epochs = self.df.loc[~self.df['learning_rate'].isna(), 'epoch']
            ax2.plot(lr_epochs, lr, 'g-', linewidth=2)
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('Learning Rate')
            ax2.set_title('学习率变化')
            ax2.grid(True, alpha=0.3)

        # 3. 损失下降速度（一阶差分）
        ax3 = plt.subplot(2, 2, 3)
        if len(train_loss) > 1:
            loss_diff = np.diff(train_loss)
            ax3.bar(range(1, len(train_loss)), loss_diff,
                   color=['green' if x < 0 else 'red' for x in loss_diff])
            ax3.axhline(y=0, color='black', linestyle='--', alpha=0.5)
            ax3.set_xlabel('Epoch')
            ax3.set_ylabel('损失变化量')
            ax3.set_title('损失下降速度（负值表示下降）')

        # 4. 损失对数图
        ax4 = plt.subplot(2, 2, 4)
        ax4.semilogy(epochs, train_loss, 'b-', linewidth=2)
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('Loss (log scale)')
        ax4.set_title('训练损失（对数坐标）')
        ax4.grid(True, alpha=0.3)

        # 添加总标题
        if 'config' in self.history:
            config = self.history['config']
            model_name = config.get('model_name', '未知模型')
            fig.suptitle(f'{model_name} 训练摘要', fontsize=16, fontweight='bold')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"训练摘要已保存到: {save_path}")
        else:
            plt.show()

        plt.close()

    def generate_report(self, output_dir: str = "training_report"):
        """
        生成完整的训练报告

        参数:
            output_dir: 报告输出目录
        """
        if self.history is None:
            print("错误: 没有训练历史数据")
            return

        os.makedirs(output_dir, exist_ok=True)

        # 1. 生成主要图表
        loss_curve_path = os.path.join(output_dir, "loss_curves.png")
        summary_path = os.path.join(output_dir, "training_summary.png")

        self.plot_loss_curves(save_path=loss_curve_path)
        self.plot_training_summary(save_path=summary_path)

        # 2. 生成CSV数据
        if self.df is not None:
            csv_path = os.path.join(output_dir, "training_data.csv")
            self.df.to_csv(csv_path, index=False, encoding='utf-8')

        print(f"训练报告已生成到: {os.path.abspath(output_dir)}")


# ============ 测试函数和示例代码 ============
def create_sample_history():
    """
    创建示例训练历史数据，用于测试绘图功能
    """
    print("正在生成示例训练历史数据...")

    # 模拟训练数据
    epochs = list(range(1, 21))
    train_losses = [2.0 * (0.9 ** (e-1)) + np.random.normal(0, 0.05) for e in epochs]
    val_losses = [2.1 * (0.92 ** (e-1)) + np.random.normal(0, 0.08) for e in epochs]

    # 模拟余弦退火学习率
    learning_rates = []
    for e in epochs:
        if e <= 2:  # warmup
            lr = 1e-5 * (e / 2)
        else:
            # 余弦退火
            progress = (e - 2) / (20 - 2)
            lr = 1e-5 * (0.5 * (1 + np.cos(np.pi * progress)))
        learning_rates.append(lr + np.random.normal(0, lr * 0.1))

    sample_history = {
        'epochs': epochs,
        'train_losses': train_losses,
        'val_losses': val_losses,
        'learning_rates': learning_rates,
        'config': {
            'model_name': 'SmolVLM-2.2B-Instruct',
            'model_path': 'HuggingFaceTB/SmolVLM-2.2B-Instruct',
            'max_epoch': 20,
            'learning_rate': 1e-5,
            'use_lora': True,
            'use_qlora': False,
            'batch_size': 8,
            'gradient_accumulation_steps': 4,
            'warmup_ratio': 0.1
        }
    }

    return sample_history


def test_plotting_functionality():
    """
    测试绘图功能是否正常
    运行此函数可以验证所有绘图功能
    """
    print("=" * 60)
    print("开始测试绘图功能...")
    print("=" * 60)

    # 创建测试目录
    test_dir = "test_plots"
    os.makedirs(test_dir, exist_ok=True)

    # 1. 创建示例数据
    print("\n1. 生成示例训练历史...")
    sample_history = create_sample_history()

    # 保存示例数据到文件
    sample_file = os.path.join(test_dir, "sample_training_history.json")
    with open(sample_file, 'w', encoding='utf-8') as f:
        json.dump(sample_history, f, indent=2, ensure_ascii=False)

    print(f"示例数据已保存到: {sample_file}")

    # 2. 测试TrainingVisualizer类
    print("\n2. 测试TrainingVisualizer类...")
    visualizer = TrainingVisualizer()

    # 加载示例数据
    visualizer.load_history(sample_file)

    # 测试各种绘图功能
    print("\n3. 测试绘图功能...")

    # 3.1 绘制损失曲线
    print("   - 绘制损失曲线...")
    loss_plot_path = os.path.join(test_dir, "test_loss_curves.png")
    visualizer.plot_loss_curves(save_path=loss_plot_path)

    # 3.2 绘制训练摘要
    print("   - 绘制训练摘要...")
    summary_plot_path = os.path.join(test_dir, "test_training_summary.png")
    visualizer.plot_training_summary(save_path=summary_plot_path)

    # 3.3 生成完整报告
    print("   - 生成完整报告...")
    report_dir = os.path.join(test_dir, "report")
    visualizer.generate_report(output_dir=report_dir)

    print("\n" + "=" * 60)
    print(" 绘图功能测试完成！")
    print("生成的文件:")
    print(f"  - 示例数据: {sample_file}")
    print(f"  - 损失曲线: {loss_plot_path}")
    print(f"  - 训练摘要: {summary_plot_path}")
    print(f"  - 完整报告: {report_dir}/")
    print("=" * 60)


def quick_visualization(filepath: str):
    """
    快速可视化函数
    输入历史文件路径，直接生成图表

    参数:
        filepath: 训练历史JSON文件路径
    """
    if not os.path.exists(filepath):
        print(f"错误: 文件不存在 - {filepath}")
        return

    # 创建可视化器
    visualizer = TrainingVisualizer()

    # 加载历史
    history = visualizer.load_history(filepath)
    if not history:
        return

    # 生成图表
    output_dir = os.path.dirname(filepath)
    base_name = os.path.splitext(os.path.basename(filepath))[0]

    # 绘制损失曲线
    loss_path = os.path.join(output_dir, f"{base_name}_loss.png")
    visualizer.plot_loss_curves(save_path=loss_path)

    # 绘制摘要
    summary_path = os.path.join(output_dir, f"{base_name}_summary.png")
    visualizer.plot_training_summary(save_path=summary_path)

    print(f"\nFinished!")
    print(f"损失曲线: {loss_path}")
    print(f"训练摘要: {summary_path}")


if __name__ == "__main__":
    print("test...")
    test_plotting_functionality()