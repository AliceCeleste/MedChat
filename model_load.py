import os
import torch
from transformers import (
    AutoProcessor,
    AutoModelForImageTextToText,
    AutoModelForVision2Seq,
    AutoModelForCausalLM,
    AutoTokenizer,
    AutoModel
)
from transformers.utils import is_flash_attn_2_available
import time


def model_loading(model_name, cache_dir, save_dir, USE_QLORA=False, bnb_config=None,
                  max_retries=3, visualization_mode=False):
    # 确定 Attention 模式
    if visualization_mode:
        # 可视化模式
        attn_impl = "eager"
        print(f"可视化模式已开启")
    elif is_flash_attn_2_available():
        # 正常训练/推理模式
        attn_impl = "flash_attention_2"
        print("使用 Flash Attention 2 模式")
    else:
        # 回退到 PyTorch 原生的 SDPA
        attn_impl = "sdpa"
        print("未检测到 Flash Attention 2 (或硬件不支持)，已回退到 SDPA 加速模式")

    # ---------------- 模型加载轮询机制 ----------------
    def load_model_with_fallback(path_or_name, is_local):
        """依次尝试不同的大模型结构类，并处理 Attention 兼容性"""

        classes_to_try = [
            AutoModelForImageTextToText,
            AutoModelForVision2Seq,
            AutoModelForCausalLM,
            AutoModel
        ]

        last_exception = None
        for model_class in classes_to_try:
            try:
                print(f"  -> 尝试使用 {model_class.__name__} 加载...")

                try:
                    # 优先尝试当前的高效 attention 模式 (SDPA 或 Flash Attention)
                    model = model_class.from_pretrained(
                        path_or_name,
                        cache_dir=cache_dir if is_local else save_dir,
                        local_files_only=is_local,
                        trust_remote_code=True,
                        dtype=torch.bfloat16,
                        _attn_implementation=attn_impl,
                        quantization_config=bnb_config if USE_QLORA else None,
                        device_map="auto"
                    )
                except Exception as inner_e:
                    # 如果报错与 attention 实现有关，强制降级为 'eager' 安全模式
                    error_msg = str(inner_e).lower()
                    if ("attention" in error_msg or "attn_implementation" in error_msg) and attn_impl != "eager":
                        print(
                            f"  触发 Attention 兼容性保护，当前模型不支持 {attn_impl}，正在降级为 'eager' 模式重试...")
                        model = model_class.from_pretrained(
                            path_or_name,
                            cache_dir=cache_dir if is_local else save_dir,
                            local_files_only=is_local,
                            trust_remote_code=True,
                            dtype=torch.bfloat16,
                            _attn_implementation="eager",  # 强制使用基础的 eager 模式
                            quantization_config=bnb_config if USE_QLORA else None,
                            device_map="auto"
                        )
                    else:
                        # 如果是其他类型的报错，继续抛出给外层循环，尝试下一个 AutoClass
                        raise inner_e

                print(f"  成功使用 {model_class.__name__} 加载模型!")
                return model
            except Exception as e:
                last_exception = e
                continue

        # 如果四个类都失败了，抛出最后的报错
        raise RuntimeError(f"所有 AutoClass 加载均失败，最后报错为: {last_exception}")

    # 优先尝试离线加载
    try:
        print(f"尝试从本地缓存加载模型 ({cache_dir})...")
        processor = AutoProcessor.from_pretrained(
            cache_dir,
            local_files_only=True,
            trust_remote_code=True  # 本地加载也需要信任远程代码
        )
        print("成功从缓存加载处理器!")

        model = load_model_with_fallback(cache_dir, is_local=True)
        return processor, model
    except Exception as e:
        print(f"缓存加载未命中或失败，准备在线下载。原因: {e}")

    # 在线加载（带重试）
    os.makedirs(save_dir, exist_ok=True)

    for attempt in range(max_retries):
        try:
            print(f"尝试从 Hugging Face 下载模型 (第 {attempt + 1}/{max_retries} 次)...")

            # 加载并保存处理器
            if attempt == 0 or 'processor' not in locals():
                processor_path = model_name
                if "BMC-smolvlm" in model_name:
                    print(f"\n拦截到缺失 Processor 的仓库：{model_name}")
                    print("正在借用官方基座 HuggingFaceTB/SmolVLM-Instruct 的配置文件...")
                    processor_path = "HuggingFaceTB/SmolVLM-Instruct"

                processor = AutoProcessor.from_pretrained(
                    processor_path,
                    cache_dir=save_dir,
                    local_files_only=False,
                    trust_remote_code=True
                )
                print("处理器下载成功！")
                processor.save_pretrained(save_dir)

            # 加载并保存模型
            model = load_model_with_fallback(model_name, is_local=False)

            # 安全序列化保存 (safetensors 格式比 bin 格式更快更安全)
            model.save_pretrained(save_dir, safe_serialization=True)
            print("模型保存到本地完成！")

            print("所有组件下载并加载成功!")
            return processor, model

        except Exception as e:
            print(f"第 {attempt + 1} 次尝试失败: {e}")

            if attempt == max_retries - 1:
                print(f"所有重试均失败: {e}")
                raise e
            wait_time = 2 ** attempt  # 指数退避
            print(f"下载失败，{wait_time}秒后重试...")
            time.sleep(wait_time)


def roberta_model_load(model_name, cache_dir, save_dir, max_retries=3):
    """
    下载并缓存 RoBERTa 模型，专门用于 BERTScore。
    """
    # 优先尝试检查本地是否完整
    # 检查 tokenizer.json 和 config.json 是否存在，作为简单的完整性校验
    if os.path.exists(os.path.join(cache_dir, "config.json")) and \
            (os.path.exists(os.path.join(cache_dir, "vocab.json")) or os.path.exists(
                os.path.join(cache_dir, "tokenizer.json"))):
        print(f"检测到本地缓存: {cache_dir}")
        return cache_dir

    os.makedirs(save_dir, exist_ok=True)

    # 在线加载（带重试）
    print(f"本地未发现完整模型，开始下载 {model_name}...")

    for attempt in range(max_retries):
        try:
            print(f"尝试下载 (第 {attempt + 1}/{max_retries} 次)...")

            tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                cache_dir=save_dir,  # 使用自定义路径而非 None
                local_files_only=False,
                resume_download=True,
                trust_remote_code=True
            )
            print("Tokenizer 下载成功！")
            tokenizer.save_pretrained(save_dir)  # 立即保存

            # BERTScore 只需要基础的 Embedding，不需要 Head
            model = AutoModel.from_pretrained(
                model_name,
                cache_dir=save_dir,
                local_files_only=False,
                resume_download=True,
                trust_remote_code=True
            )
            print("Model 下载成功！")
            model.save_pretrained(save_dir)

            print(f"所有组件已保存至: {save_dir}")
            return save_dir

        except Exception as e:
            print(f"第 {attempt + 1} 次尝试失败: {e}")

            if attempt == max_retries - 1:
                print(f"所有重试均失败，请检查网络设置。")
                raise e

            wait_time = 2 ** attempt  # 指数退避
            print(f"等待 {wait_time} 秒后重试...")
            time.sleep(wait_time)


if __name__ == '__main__':
    # model_size = "2.2B"
    # model_path = f"HuggingFaceTB/SmolVLM-{model_size}-Instruct"
    # cache_dir = os.path.join('models', 'pretrained_cache', f'smolvlm-{model_size}-Instruct')
    model_path = f"OpenGVLab/InternVL3-2B"
    cache_dir = os.path.join('models', 'pretrained_cache', model_path.split('/')[-1])
    print(f'cache_dir = {cache_dir}')
    save_dir = cache_dir

    print(f"============= 测试模型加载: {model_path} =============")
    processor, model = model_loading(model_path, cache_dir, save_dir, USE_QLORA=False, bnb_config=None)
    # print(model.config._attn_implementation)


    try:
        target_model = "roberta-large"
        print(f"\n============= 测试模型加载: {target_model} =============")
        cache_path = os.path.join('models', 'pretrained_cache', target_model)
        model_path_bert = roberta_model_load(target_model, cache_path, cache_path)
        print(f"准备计算 BERTScore，使用模型路径: {model_path_bert}")

        from bert_score import BERTScorer

        preds = ["The patient has a large tumor in the left lung."]
        refs = ["A large tumor is visible in the patient's left lung."]

        scorer = BERTScorer(
            model_type=model_path_bert,
            num_layers=17,
            lang=None,
            rescale_with_baseline=False,
            device=None
        )

        # 计算分数
        P, R, F1 = scorer.score(preds, refs)
        # 添加 .item() 提取纯数字，避免 Tensor 格式导致 print 报错
        print(f"F1 Score 测试计算结果: {F1.mean().item():.4f}")

    except Exception as e:
        print(f"流程终止: {e}")
