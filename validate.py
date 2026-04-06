import torch
import torch.nn.functional as F
from tqdm import tqdm
from smolvlm_inputs import prepare_smolvlm_inputs


def validate(model, val_loader, processor, accelerator, epoch, image_token_id=None, max_val_samples=2000):
    """
    验证函数
    在验证集上评估模型性能

    返回:
        val_loss: 平均验证损失
    """
    model.eval()  # 设置为评估模式
    total_val_loss = 0
    val_steps = 0

    print(f"\n开始验证 (epoch {epoch})...")

    # 限制验证样本数，避免验证时间过长
    num_val_samples = min(val_loader.num_samples, max_val_samples)

    with torch.no_grad():  # 不计算梯度
        for i in tqdm(range(num_val_samples), desc="验证进度", leave=False):
            try:
                # 获取验证数据
                batch = val_loader.next_sample(i)

                # 准备输入
                inputs = prepare_smolvlm_inputs(processor, batch)

                # 设置labels
                # labels = inputs["input_ids"].clone()
                # labels[labels == processor.tokenizer.pad_token_id] = -100
                # if image_token_id is not None:
                #     labels[labels == image_token_id] = -100
                # inputs["labels"] = labels

                # 移动到accelerator设备
                inputs = {k: v.to(accelerator.device) for k, v in inputs.items()}

                # 前向传播
                output = model(**inputs)
                loss = output.loss

                # 累积损失
                total_val_loss += loss.item()
                val_steps += 1

            except Exception as e:
                print(f"验证步骤 {i} 失败: {e}")
                continue

    # 计算平均验证损失
    avg_val_loss = total_val_loss / val_steps if val_steps > 0 else float('inf')

    print(f"验证完成: 平均损失 = {avg_val_loss:.4f}, 样本数 = {val_steps}")

    model.train()  # 恢复训练模式
    return avg_val_loss


def validate_batch(model, val_loader, processor, accelerator, epoch, max_val_samples=2000,
                   USE_MASK=False, mask_loss_fn=None, MASK_LOSS_WEIGHT=1.0):
    """
    批处理验证函数
    """
    model.eval()

    total_val_loss = 0
    total_vqa_loss = 0
    total_mask_loss = 0

    val_batches = 0
    total_samples = 0
    mask_samples = 0

    print(f"\n开始验证 (epoch {epoch})...")

    with torch.no_grad():
        # 限制验证批次数量
        max_val_batches = (max_val_samples + val_loader.batch_size - 1) // val_loader.batch_size

        for i, batch in enumerate(tqdm(val_loader, desc="验证进度", leave=False)):
            if i >= max_val_batches:
                break

            try:
                inputs = prepare_smolvlm_inputs(processor, batch)

                inputs = {k: v.to(accelerator.device) for k, v in inputs.items()}

                # 前向传播
                output = model(**inputs)
                vqa_loss = output.loss  # 取出原始 VQA Loss

                batch_size_actual = len(batch['images']) if isinstance(batch['images'], list) else \
                batch['images'].shape[0]

                # 累积纯 VQA Loss
                total_vqa_loss += vqa_loss.item() * batch_size_actual

                loss = vqa_loss

                adapter = None
                if USE_MASK and 'masks' in batch and mask_loss_fn is not None:
                    try:
                        adapter = getattr(model, 'medical_adapter', None)
                        if adapter is None and hasattr(model, 'module'):
                            adapter = getattr(model.module, 'medical_adapter', None)

                        if adapter is not None and getattr(adapter, 'last_attn_map', None) is not None:
                            attn_map = adapter.last_attn_map
                            gt_masks = batch['masks'].to(device=accelerator.device, dtype=attn_map.dtype)

                            if gt_masks.dim() == 3:
                                gt_masks = gt_masks.unsqueeze(1)

                            batch_size = gt_masks.shape[0]
                            total_maps = attn_map.shape[0]

                            if total_maps % batch_size == 0:
                                num_crops = total_maps // batch_size
                                attn_map_reshaped = attn_map.view(
                                    batch_size, num_crops, 1, attn_map.shape[2], attn_map.shape[3]
                                )
                                attn_map_global = attn_map_reshaped[:, -1, :, :, :]

                                target_size = gt_masks.shape[-2:]

                                attn_map_upsampled = F.interpolate(
                                    attn_map_global,
                                    size=target_size,
                                    mode='bilinear',
                                    align_corners=False
                                )

                                gt_masks_norm = gt_masks.clone()
                                if gt_masks_norm.max() > 1:
                                    gt_masks_norm = gt_masks_norm / 255.0
                                gt_masks_norm = (gt_masks_norm > 0.5).float()
                                gt_masks_norm = gt_masks_norm.to(dtype=attn_map_upsampled.dtype)

                                m_loss = mask_loss_fn(attn_map_upsampled, gt_masks_norm)

                                total_mask_loss += m_loss.item() * batch_size_actual
                                mask_samples += batch_size_actual

                                loss = vqa_loss + MASK_LOSS_WEIGHT * m_loss

                            adapter.last_attn_map = None

                    except Exception as e_mask:
                        print(f"验证集 Mask Loss 计算失败: {e_mask}")
                        if adapter is not None:
                            adapter.last_attn_map = None
                else:
                    adapter = getattr(model, 'medical_adapter', None)
                    if adapter is None and hasattr(model, 'module'):
                        adapter = getattr(model.module, 'medical_adapter', None)
                    if adapter is not None:
                        adapter.last_attn_map = None

                # 累积组合总损失
                total_val_loss += loss.item() * batch_size_actual
                total_samples += batch_size_actual
                val_batches += 1

            except Exception as e:
                print(f"验证批次失败: {e}")
                adapter = getattr(model, 'medical_adapter', None)
                if adapter is None and hasattr(model, 'module'):
                    adapter = getattr(model.module, 'medical_adapter', None)
                if adapter is not None:
                    adapter.last_attn_map = None
                continue

    # 分别计算三项平均损失
    avg_val_loss = total_val_loss / total_samples if total_samples > 0 else float('inf')
    avg_vqa_loss = total_vqa_loss / total_samples if total_samples > 0 else float('inf')
    avg_mask_loss = total_mask_loss / mask_samples if mask_samples > 0 else 0.0

    print(f"验证完成 (Epoch {epoch}): ")
    print(f"  总平均损失 (Total Loss) : {avg_val_loss:.4f}, 样本数 = {total_samples}, 批次 = {val_batches}")
    print(f"  -> VQA 平均损失 (VQA Loss): {avg_vqa_loss:.4f}")
    print(f"  -> Mask 平均损失 (Mask Loss): {avg_mask_loss:.4f} (基于 {mask_samples} 个样本计算)")

    model.train()

    return avg_vqa_loss
