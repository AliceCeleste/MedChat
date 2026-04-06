import numpy as np
import cv2
from PIL import Image


def apply_clahe(image, clip_limit=2.0, tile_grid_size=(8, 8)):
    """
    应用 CLAHE 增强医学图像对比度

    参数:
        image: PIL Image 对象 (RGB模式)
        clip_limit: 对比度限制阈值 (越高对比度越强，但噪声也会放大，建议 2.0-4.0)
        tile_grid_size: 切块大小 (通常 (8,8))
    """
    # 转为 Numpy 数组
    img_np = np.array(image)

    if len(img_np.shape) == 2:  # 灰度图
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        img_enhanced = clahe.apply(img_np)

    elif len(img_np.shape) == 3:  # RGB图
        # 转为 LAB 颜色空间
        lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)

        # 创建 CLAHE 对象并应用到 L 通道
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        l_enhanced = clahe.apply(l)

        # 合并通道
        lab_enhanced = cv2.merge((l_enhanced, a, b))

        # 转回 RGB
        img_enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2RGB)

    else:
        return image  # 异常格式直接返回原图

    return Image.fromarray(img_enhanced)