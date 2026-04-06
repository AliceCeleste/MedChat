
def prepare_smolvlm_inputs(processor, batch_data):
    """
    为SmolVLM模型准备输入数据
    """
    images = batch_data['images']
    questions = batch_data['questions']
    answers = batch_data['answers']

    batch_messages = []
    processed_images = []

    # 构建对话模板
    for image, question, answer in zip(images, questions, answers):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Answer briefly."},
                    {"type": "image"},
                    {"type": "text", "text": question}
                ]
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": answer}
                ]
            }
        ]
        batch_messages.append(messages)

        if image.mode != 'RGB':
            image = image.convert('RGB')
        processed_images.append([image])

    # 批处理文本
    texts = []
    for messages in batch_messages:
        # 生成完整的对话文本
        text = processor.apply_chat_template(messages, add_generation_prompt=False)
        texts.append(text.strip())

    # 批处理图像和文本
    inputs = processor(
        images=processed_images,
        text=texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=8192
    )

    # ============ Label Masking ============
    input_ids = inputs["input_ids"]
    labels = input_ids.clone()

    # 默认将所有标签设为 -100
    labels[:] = -100

    # 遍历 Batch 中的每个样本，只把 Answer 部分的标签还原
    for i, answer in enumerate(answers):
        valid_len = inputs["attention_mask"][i].sum().item()

        answer_tokens = processor.tokenizer.encode(" " + answer, add_special_tokens=False)
        answer_len = len(answer_tokens)

        target_len = answer_len + 1

        if target_len > valid_len:
            target_len = valid_len

        start_idx = valid_len - target_len
        end_idx = valid_len

        labels[i, start_idx:end_idx] = input_ids[i, start_idx:end_idx]

    inputs["labels"] = labels

    return inputs



def prepare_smolvlm_eval_input(processor, image, question, device):
    """
    为评估SmolVLM模型准备输入数据（单个样本）
    """
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Answer briefly."},
                {"type": "image"},
                {"type": "text", "text": question}
            ]
        }
    ]
    text = processor.apply_chat_template(messages, add_generation_prompt=True)

    # 确保图像是RGB格式
    if image.mode != 'RGB':
        image = image.convert('RGB')

    # 同时处理图像和文本
    inputs = processor(
        images=[image],
        text=text.strip(),
        return_tensors="pt",
        padding=True,
        truncation=False
    )

    # 移动到指定设备
    inputs = {k: v.to(device) for k, v in inputs.items()}

    return inputs
