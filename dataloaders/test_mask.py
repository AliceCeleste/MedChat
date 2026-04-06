import os
import random
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

from data_helper import Slake_Loader


def test_slake_masks(base_dir, json_filename, num_samples=5, save_path="mask_visualization.png"):
    """
    随机抽取样本，可视化 Mask 叠加效果，并保存为本地图片。
    同时打印出生成了“全黑 Mask”的样本信息，方便排查漏网之鱼。
    """

    print(f"正在初始化加载器 (将寻找 {num_samples} 个有效 Mask 样本)...")

    test_loader = Slake_Loader(
        base_dir=base_dir,
        json_filename=json_filename,
        batch_size=1,
        shuffle=True
    )

    dataset = test_loader.dataset
    print(f"加载成功，共 {len(dataset)} 个样本。开始检索...")

    # 创建画布
    fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4 * num_samples))

    if num_samples == 1:
        axes = np.expand_dims(axes, axis=0)

    found_valid = 0
    black_mask_count = 0
    idx = 0

    # 手动生成一个包含所有索引的列表，并将其随机打乱
    all_indices = list(range(len(dataset)))
    random.shuffle(all_indices)

    while found_valid < num_samples and idx < len(dataset):
        # 从打乱后的列表里取真实的索引
        random_idx = all_indices[idx]
        sample = dataset[random_idx]
        idx += 1

        # 打印原始 mask.png 信息
        img_folder = os.path.dirname(
            os.path.join(dataset.img_dir, sample['image_name'])
        )
        mask_png_path = os.path.join(img_folder, 'mask.png')

        if os.path.exists(mask_png_path):
            test_img = Image.open(mask_png_path)
            test_arr = np.array(test_img)
            print(f"\n--- 分析 {sample['image_name']} 的 mask.png ---")
            print(f"图片模式 (Mode): {test_img.mode}")
            print(f"数组形状 (Shape): {test_arr.shape}")
            # 打印这张图里包含的所有不重复的像素值
            print(f"包含的像素值 (Unique Values): {np.unique(test_arr)}")
            # break  # 打印一个就够了，直接退出循环

        mask_tensor = sample['mask']
        img_pil = sample['image']
        q = sample['question']
        a = sample['answer']
        location = sample['image_organ']
        img_name = sample['image_name']

        # 统一 mask 类型
        if isinstance(mask_tensor, torch.Tensor):
            mask_np = mask_tensor.detach().cpu().numpy()
        else:
            mask_np = np.array(mask_tensor)

        mask_np = np.squeeze(mask_np)

        # 处理 RGB / RGBA mask（只取第一个通道）
        if mask_np.ndim == 3:
            mask_np = mask_np[:, :, 0]

        # 拦截并打印全黑 Mask 的详细信息
        if mask_np.max() == 0:
            black_mask_count += 1
            print(f"发现全黑 Mask #{black_mask_count}]")
            print(f"  图片: {img_name}")
            print(f"  问题: {q}")
            print(f"  答案: {a}")
            print(f"  位置: {location}\n")
            continue  # 跳过画图，继续找下一个

        # 找到了非黑的有效 Mask，准备画图
        row = found_valid
        found_valid += 1

        # resize image 以匹配 mask
        img_resized = img_pil.resize((mask_np.shape[1], mask_np.shape[0]))

        # --- 第一列：原图 ---
        axes[row, 0].imshow(img_resized)
        axes[row, 0].set_title(f"Image: {img_name}\nLocation: {location}", fontsize=14)
        axes[row, 0].axis('off')

        # --- 第二列：生成的 Mask ---
        axes[row, 1].imshow(mask_np, cmap='gray')
        # 把 Q 和 A 写在标题上
        axes[row, 1].set_title(f"Q: {q}\nA: {a}", fontsize=14, color='black', wrap=True)
        axes[row, 1].axis('off')

        # --- 第三列：叠加效果 (Overlay) ---
        axes[row, 2].imshow(img_resized)
        # 用红色半透明显示 Mask
        axes[row, 2].imshow(mask_np, cmap='Reds', alpha=0.5)
        axes[row, 2].set_title("Overlay (Image + Mask)", fontsize=14)
        axes[row, 2].axis('off')

    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')

    print(f"\n成功生成了 {found_valid} 个有效样本的可视化图表！")
    print(f"图像已保存至: {os.path.abspath(save_path)}")
    print(f"检索过程中共遇到了 {black_mask_count} 个全黑 Mask 样本。")

    # 如果在有界面的环境，可以选择弹窗显示
    # plt.show()


if __name__ == '__main__':
    base_directory = "../datasets/Slake"
    json_file = "train.json"

    output_png = "../res/mask_test/mask_test_results.png"

    test_slake_masks(
        base_dir=base_directory,
        json_filename=json_file,
        num_samples=2,
        save_path=output_png
    )