import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


class GTELargeEN:
    def __init__(
        self,
        device,
        normalize=True,
        max_length=256,
        torch_dtype=torch.float16,
        use_autocast=True,
        attn_impl='sdpa',
        use_memory_efficient_attention=True,
    ):
        self.device = device
        self.max_length = max_length
        self.use_autocast = use_autocast and device.type == 'cuda'

        model_path = 'Alibaba-NLP/gte-large-en-v1.5'
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)

        # 优先尝试开启 memory-efficient attention / fused SDPA
        model_kwargs = dict(
            trust_remote_code=True,
            unpad_inputs=True,
            torch_dtype=torch_dtype,
        )
        if use_memory_efficient_attention:
            model_kwargs['use_memory_efficient_attention'] = True
        if attn_impl and attn_impl != 'none':
            model_kwargs['attn_implementation'] = attn_impl

        try:
            self.model = AutoModel.from_pretrained(
                model_path, **model_kwargs).to(device)
        except Exception:
            # 兼容旧版本 transformers / 模型未支持的参数，回退到默认注意力
            model_kwargs.pop('use_memory_efficient_attention', None)
            model_kwargs.pop('attn_implementation', None)
            self.model = AutoModel.from_pretrained(
                model_path, **model_kwargs).to(device)
        self.model.eval()
        self.normalize = normalize

    @torch.no_grad()
    def embed(self, text_list):
        if len(text_list) == 0:
            return torch.zeros(0, 1024)

        batch_dict = self.tokenizer(
            text_list,
            max_length=self.max_length,
            padding=True,
            truncation=True,
            return_tensors='pt').to(self.device)

        if self.use_autocast and self.device.type == 'cuda':
            # 新接口，兼容 torch>=2.3
            with torch.amp.autocast('cuda', dtype=self.model.dtype):
                outputs = self.model(**batch_dict).last_hidden_state
        else:
            outputs = self.model(**batch_dict).last_hidden_state

        emb = outputs[:, 0]

        if self.normalize:
            emb = F.normalize(emb, p=2, dim=1)

        return emb.cpu()

    def __call__(self, q_text, text_entity_list, relation_list):
        # 合并 entity + relation，一次 forward
        all_texts = text_entity_list + relation_list

        q_emb = self.embed([q_text])

        if len(all_texts) > 0:
            all_embs = self.embed(all_texts)
            entity_embs = all_embs[:len(text_entity_list)]
            relation_embs = all_embs[len(text_entity_list):]
        else:
            entity_embs = torch.zeros(0, 1024)
            relation_embs = torch.zeros(0, 1024)

        return q_emb, entity_embs, relation_embs
