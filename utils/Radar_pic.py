import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, RegularPolygon
from matplotlib.projections.polar import PolarAxes
from matplotlib.projections import register_projection


def radar_factory(num_vars, frame='circle'):
    """
    创建一个具有 `num_vars` 个轴的雷达图投影。
    """
    # 计算均匀分布的轴角度
    theta = np.linspace(0, 2 * np.pi, num_vars, endpoint=False)

    class RadarAxes(PolarAxes):
        name = 'radar'

        # 旋转绘图，使第一个轴位于顶部

        def fill(self, *args, closed=True, **kwargs):
            """Override fill so that line is closed by default"""
            return super().fill(closed=closed, *args, **kwargs)

        def plot(self, *args, **kwargs):
            """Override plot so that line is closed by default"""
            lines = super().plot(*args, **kwargs)
            for line in lines:
                self._close_line(line)

        def _close_line(self, line):
            x, y = line.get_data()
            # 标记起点和终点是否相同，如果不相同则闭合
            if x[0] != x[-1]:
                x = np.concatenate((x, [x[0]]))
                y = np.concatenate((y, [y[0]]))
                line.set_data(x, y)

        # 自定义 set_varlabels
        def set_varlabels(self, labels, offset=0.15):  # 稍微再增加一点偏移
            # 1. 强制清空原有的刻度标签，连同它们看不见的背景框一起杀掉
            self.set_xticks(theta)
            self.set_xticklabels([])
            # 禁用 x 轴刻度线的显示，防止残留影响
            self.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)

            # 获取当前的纵轴范围
            r_max = self.get_ylim()[1]
            r_min = self.get_ylim()[0]
            r_range = r_max - r_min

            # 计算文本标签的径向距离 (相对于量程的偏移)
            label_dist = r_max + (r_range * offset)

            for i, (lab, th) in enumerate(zip(labels, theta)):
                # 根据文本所在的象限，确定精确的对齐方式
                ha = 'center'
                va = 'center'

                # 顶部/底部对齐
                if np.sin(th) > 0.1:  # 顶部区域 (90度附近)
                    va = 'bottom'
                elif np.sin(th) < -0.1:  # 底部区域 (270度附近)
                    va = 'top'

                # 左侧/右侧对齐
                if np.cos(th) > 0.1:  # 右侧区域 (0度附近)
                    ha = 'left'
                elif np.cos(th) < -0.1:  # 左侧区域 (180度附近)
                    ha = 'right'

                # 手动绘制纯净文本，设置 zorder 确保它在最上层
                self.text(th, label_dist, lab,
                          ha=ha, va=va, fontweight='normal', size=10,
                          rotation=0, zorder=20)

        def _gen_axes_patch(self):
            # 这里的 frame 决定了外框是圆形还是多边形
            if frame == 'circle':
                return Circle((0.5, 0.5), 0.5)
            elif frame == 'polygon':
                return RegularPolygon((0.5, 0.5), num_vars, radius=.5)
            else:
                raise ValueError("Unknown value for 'frame': %s" % frame)

        def configure_subplots(self):
            # 移除极坐标默认的圆形外框，后面自定义
            pass

    register_projection(RadarAxes)
    return theta


# 设定实验数据
# A. 评估指标名称
spoke_labels = [
    'Overall Acc\n(%)',
    'Closed Acc\n(%)',
    'Open Acc\n(%)',
    'BLEU-1\n(%)',
    'ROUGE-1\n(%)',
    'ROUGE-L\n(%)',
    'BERTScore\n(%)'
]

# B. 模型的名称
model_names = [
    'SmolVLM2-2.2B', 'PaliGemma-3B-mix-448', 'BMC-smolvlm1-2.2B', 'InternVL3-2B', 'Qwen3-VL-4B',
    'MedGemma-4B-it', 'Hulu-Med-4B', 'SmolVLM-MDA (Ours)'
]

# C. 实验数据
data = np.array([
    [25.92, 58.17,  5.12, 30.37, 33.34, 33.23, 90.03],
    [37.42, 59.13, 23.41, 38.79, 42.11, 42.07, 94.28],
    [39.87, 55.29, 29.92, 43.07, 45.50, 45.28, 95.04],
    [52.31, 70.43, 40.62, 55.56, 58.69, 58.55, 95.60],
    [55.70, 79.57, 40.31, 57.93, 60.31, 60.25, 95.75],
    [59.94, 82.45, 45.43, 62.50, 64.99, 64.99, 96.55],
    [70.12, 86.06, 59.84, 73.26, 75.02, 74.79, 97.21],
    [82.00, 88.45, 78.75, 84.09, 84.68, 84.41, 97.80]
])

# 数据直接使用原始数据画图，直观反映百分比。
data_to_plot = data

# 开始画图
N = len(spoke_labels)
theta = radar_factory(N, frame='polygon')  # 设置外框为多边形

# 设置学术风格字体
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['font.size'] = 10

fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection='radar'))

fig.subplots_adjust(top=0.90, bottom=0.15, left=0.1, right=0.9)

r_min = 0
r_max = 100
ax.set_ylim(r_min, r_max)

grid_ticks = np.arange(r_min, r_max + 1, 10)
ax.set_rgrids(grid_ticks, fmt='%d%%', color='grey', size=9) # 添加 % 符号

colors = plt.cm.tab10.colors

# 绘制每个模型的数据
for d, model_name, color in zip(data_to_plot, model_names, colors):
    # Ours 模型通常需要加粗强调
    linewidth = 2.0 if 'Ours' in model_name else 1.5
    alpha = 0.16 if 'Ours' in model_name else 0.1

    # 绘制折线：加入 clip_on=False 防止边缘被切，zorder=10 保证线条浮在网格上方
    ax.plot(theta, d, color=color, linewidth=linewidth, label=model_name,
            marker='o', markersize=4,
            clip_on=False, zorder=10)

    # 填充区域：同样关闭裁剪
    ax.fill(theta, d, facecolor=color, alpha=alpha,
            clip_on=False, zorder=9)

ax.spines['polar'].set_zorder(0)

ax.set_varlabels(spoke_labels, offset=0.03)

leg = ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.10),
                ncol=3, fancybox=True, shadow=False, fontsize=10, frameon=True)

for text in leg.get_texts():
    if 'ours' in text.get_text().lower():
        text.set_fontweight('bold')  # 将字体设置为加粗

# 增加网格线的美观度
ax.grid(True, linestyle='--', color='grey', alpha=0.5)

# 保存图片
plt.savefig('experimental_results_radar.png', bbox_inches='tight', dpi=300)

print("雷达图已生成并保存")

# 显示图形
plt.show()