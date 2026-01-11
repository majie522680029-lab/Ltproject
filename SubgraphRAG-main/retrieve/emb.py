import os
import torch

from datasets import load_dataset
from tqdm import tqdm

from src.config.emb import load_yaml
from src.dataset.emb import EmbInferDataset


def get_emb(
    subset,
    text_encoder,
    save_file,
    checkpoint_steps=500,
    batch_size=8,
    entity_batch_size=128):
    """
    支持断点续跑的 embedding 计算。
    """
    # ========= 断点文件 =========
    progress_file = save_file + ".progress.pt"

    # ========= 如果已有进度，加载 =========
    if os.path.exists(progress_file) and os.path.exists(save_file):
        print(f"[RESUME] 加载已经存在的embeding {save_file}")
        emb_dict = torch.load(save_file)
        done_ids = set(emb_dict.keys())
    else:
        emb_dict = dict()
        done_ids = set()

    # 控制保存频率，避免每条样本都写盘导致 I/O 过慢
    pending_since_last_save = 0
    batch_samples = []

    def flush_batch():
        nonlocal batch_samples, pending_since_last_save
        if len(batch_samples) == 0:
            return

        # 批量跑问题文本
        ids = [s[0] for s in batch_samples]
        q_texts = [s[1] for s in batch_samples]
        q_embs = text_encoder.embed(q_texts)

        # 批量跑实体+关系文本（长度不等，用扁平化+切分方式）
        all_texts = []
        counts = []
        for _, _, text_entity_list, relation_list in batch_samples:
            counts.append((len(text_entity_list), len(relation_list)))
            all_texts.extend(text_entity_list + relation_list)

        if len(all_texts) > 0:
            all_embs_list = []
            for start in range(0, len(all_texts), entity_batch_size):
                chunk = all_texts[start:start + entity_batch_size]
                all_embs_list.append(text_encoder.embed(chunk))
            all_embs = torch.cat(all_embs_list, dim=0)
        else:
            all_embs = q_embs.new_zeros((0, q_embs.shape[1]))

        idx = 0
        for j, sample_id in enumerate(ids):
            num_ent, num_rel = counts[j]
            entity_embs = all_embs[idx: idx + num_ent]
            relation_embs = all_embs[idx + num_ent: idx + num_ent + num_rel]
            idx += num_ent + num_rel

            emb_dict[sample_id] = {
                'q_emb': q_embs[j:j + 1],
                'entity_embs': entity_embs,
                'relation_embs': relation_embs
            }

        pending_since_last_save += len(batch_samples)
        batch_samples = []

        # ---- 仅在达到 checkpoint 时落盘，减少频繁写盘 ----
        if pending_since_last_save >= checkpoint_steps:
            torch.save(emb_dict, save_file)
            torch.save({'done_ids': list(emb_dict.keys())}, progress_file)
            pending_since_last_save = 0

    # ========= 主循环 =========
    for i in tqdm(range(len(subset))):
        id, q_text, text_entity_list, relation_list = subset[i]

        # ---- 已算过就跳过 ----
        if id in done_ids:
            continue

        batch_samples.append((id, q_text, text_entity_list, relation_list))

        if len(batch_samples) >= batch_size:
            flush_batch()

    # ========= 收尾：处理剩余批次，并确保最终结果落盘 =========
    flush_batch()

    # ========= 收尾：确保最终结果落盘 =========
    torch.save(emb_dict, save_file)
    torch.save({'done_ids': list(emb_dict.keys())}, progress_file)

    print(f"[DONE] Saved embeddings to {save_file}")


def main(args):
    # Modify the config file for advanced settings and extensions.
    config_file = f'configs/emb/gte-large-en-v1.5/{args.dataset}.yaml'
    config = load_yaml(config_file)

    torch.set_num_threads(config['env']['num_threads'])

    if args.dataset == 'cwq':
        input_file = "rmanluo/RoG-cwq"
    else:
        input_file = os.path.join('ml1996', 'webqsp')

    train_set = load_dataset(input_file, split='train')
    val_set = load_dataset(input_file, split='validation')
    test_set = load_dataset(input_file, split='test')

    # 可选：只取前 N 条做快速子集
    def maybe_slice(ds, max_n):
        if (max_n is None) or (max_n <= 0):
            return ds
        return ds.select(range(min(len(ds), max_n)))

    train_set = maybe_slice(train_set, args.train_max)
    val_set = maybe_slice(val_set, args.val_max)
    test_set = maybe_slice(test_set, args.test_max)

    print(f"[DATA] train={len(train_set)} (limit={args.train_max}) | "
          f"val={len(val_set)} (limit={args.val_max}) | "
          f"test={len(test_set)} (limit={args.test_max})")

    # 如果使用子集或强制，跳过已存在的 processed cache
    force_reprocess = args.force_reprocess or any(
        max_n is not None and max_n > 0
        for max_n in [args.train_max, args.val_max, args.test_max]
    )

    entity_identifiers = []
    with open(config['entity_identifier_file'], 'r') as f:
        for line in f:
            entity_identifiers.append(line.strip())
    entity_identifiers = set(entity_identifiers)

    save_dir = f'data_files/{args.dataset}/processed'
    os.makedirs(save_dir, exist_ok=True)

    train_set = EmbInferDataset(
        train_set,
        entity_identifiers,
        os.path.join(save_dir, 'train.pkl'),
        force_reprocess=force_reprocess)

    val_set = EmbInferDataset(
        val_set,
        entity_identifiers,
        os.path.join(save_dir, 'val.pkl'),
        force_reprocess=force_reprocess)

    test_set = EmbInferDataset(
        test_set,
        entity_identifiers,
        os.path.join(save_dir, 'test.pkl'),
        force_reprocess=force_reprocess,
        skip_no_topic=False,
        skip_no_ans=False)

    device = torch.device('cuda:0')

    text_encoder_name = config['text_encoder']['name']
    if text_encoder_name == 'gte-large-en-v1.5':
        from src.model.text_encoders import GTELargeEN
        dtype = torch.float16 if args.precision == 'fp16' else torch.float32
        text_encoder = GTELargeEN(
            device,
            max_length=args.max_length,
            torch_dtype=dtype,
            use_autocast=(args.precision == 'fp16'),
            attn_impl=args.attn_impl,
            use_memory_efficient_attention=not args.disable_memory_efficient_attn)
    else:
        raise NotImplementedError(text_encoder_name)

    emb_save_dir = f'data_files/{args.dataset}/emb/{text_encoder_name}'
    os.makedirs(emb_save_dir, exist_ok=True)

    # ========= 支持断点的 embedding =========
    get_emb(
        train_set,
        text_encoder,
        os.path.join(emb_save_dir, 'train.pth'),
        checkpoint_steps=args.checkpoint_steps,
        batch_size=args.batch_size,
        entity_batch_size=args.entity_batch_size)
    get_emb(
        val_set,
        text_encoder,
        os.path.join(emb_save_dir, 'val.pth'),
        checkpoint_steps=args.checkpoint_steps,
        batch_size=args.batch_size,
        entity_batch_size=args.entity_batch_size)
    get_emb(
        test_set,
        text_encoder,
        os.path.join(emb_save_dir, 'test.pth'),
        checkpoint_steps=args.checkpoint_steps,
        batch_size=args.batch_size,
        entity_batch_size=args.entity_batch_size)


if __name__ == '__main__':
    from argparse import ArgumentParser

    parser = ArgumentParser('Text Embedding Pre-Computation for Retrieval')
    parser.add_argument(
        '-d', '--dataset',
        type=str,
        required=True,
        choices=['webqsp', 'cwq'],
        help='Dataset name'
    )
    parser.add_argument(
        '--checkpoint-steps',
        type=int,
        default=500,
        help='How many new samples to accumulate before saving to disk'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=8,
        help='Batch size for embedding computation (question + entity + relation texts)'
    )
    parser.add_argument(
        '--entity-batch-size',
        type=int,
        default=128,
        help='Chunk size for entity+relation texts inside a batch to avoid OOM'
    )
    parser.add_argument(
        '--attn-impl',
        type=str,
        default='sdpa',
        choices=['sdpa', 'flash_attention_2', 'none'],
        help='Attention backend for encoder: sdpa (PyTorch fused), flash_attention_2 (if available), or none (eager)'
    )
    parser.add_argument(
        '--disable-memory-efficient-attn',
        action='store_true',
        help='Force disable xformers/flash-style memory efficient attention'
    )
    parser.add_argument(
        '--max-length',
        type=int,
        default=256,
        help='Tokenizer max_length for encoder (smaller saves time/memory)'
    )
    parser.add_argument(
        '--precision',
        type=str,
        default='fp16',
        choices=['fp16', 'fp32'],
        help='Computation precision for text encoder'
    )
    parser.add_argument('--train-max', type=int, default=None,
                        help='Only use first N train samples (for quick runs)')
    parser.add_argument('--val-max', type=int, default=None,
                        help='Only use first N val samples (for quick runs)')
    parser.add_argument('--test-max', type=int, default=None,
                        help='Only use first N test samples (for quick runs)')
    parser.add_argument('--force-reprocess', action='store_true',
                        help='Ignore existing processed .pkl cache and rebuild')
    args = parser.parse_args()

    main(args)
