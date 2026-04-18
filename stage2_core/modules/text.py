# stage2_core/modules/text.py
# drop torch.hub; use HuggingFace transformers directly
# keeps original API: tokenize(...) returns token_ids tensor,
# bert_embed(token_ids, ...) returns last-layer embeddings (CLS or masked-mean)

import os
import torch
from einops import rearrange
from transformers import AutoTokenizer, AutoModel

# singletons
_TOKENIZER = None
_BERT = None
BERT_MODEL_DIM = 768  # for bert-base-cased

def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_tokenizer():
    global _TOKENIZER
    if _TOKENIZER is None:
        # use_fast=True 可显著加速
        _TOKENIZER = AutoTokenizer.from_pretrained("bert-base-cased", use_fast=True)
        if _TOKENIZER.pad_token is None:
            # 某些 BERT 变体未显式设置 pad_token
            _TOKENIZER.pad_token = _TOKENIZER.eos_token or _TOKENIZER.sep_token or "[PAD]"
            _TOKENIZER.pad_token_id = _TOKENIZER.convert_tokens_to_ids(_TOKENIZER.pad_token)
    return _TOKENIZER

def get_bert():
    global _BERT
    if _BERT is None:
        _BERT = AutoModel.from_pretrained("bert-base-cased")
        _BERT.eval()
        _BERT.to(_device())
    return _BERT

def tokenize(texts, add_special_tokens=True):
    """
    兼容原接口：返回 token_ids (LongTensor)。
    texts: str 或 List[str]
    """
    if not isinstance(texts, (list, tuple)):
        texts = [texts]

    tok = get_tokenizer()
    enc = tok(
        texts,
        add_special_tokens=add_special_tokens,
        padding=True,
        truncation=True,
        return_tensors="pt"
    )
    # 与旧接口保持一致：只返回 input_ids
    token_ids = enc["input_ids"].to(_device())
    return token_ids

@torch.no_grad()
def bert_embed(
    token_ids: torch.Tensor,
    return_cls_repr: bool = False,
    eps: float = 1e-8,
    pad_id: int = None
):
    """
    与旧实现保持一致：
    - return_cls_repr=True  -> 返回 [CLS] 表示
    - 否则返回 masked mean（不含 CLS）
    """
    tok = get_tokenizer()
    if pad_id is None:
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    dev = _device()
    token_ids = token_ids.to(dev)
    mask = (token_ids != pad_id).to(dev)

    model = get_bert()  # 已在 to(device)
    outputs = model(
        input_ids=token_ids,
        attention_mask=mask,
        output_hidden_states=True
    )
    hidden = outputs.last_hidden_state  # [B, T, H]

    if return_cls_repr:
        return hidden[:, 0]  # [CLS]

    # masked mean over tokens excluding [CLS]
    if hidden.size(1) > 1:
        token_mask = mask[:, 1:]  # exclude CLS
        token_mask = rearrange(token_mask, "b n -> b n 1")
        numer = (hidden[:, 1:] * token_mask).sum(dim=1)
        denom = token_mask.sum(dim=1).clamp_min(eps)
        return numer / denom
    else:
        # 只有 CLS 的极端情况，退化为 CLS
        return hidden[:, 0]
# # the code from https://github.com/lucidrains/video-diffusion-pytorch
# import torch
# from einops import rearrange

# from transformers import AutoTokenizer, AutoModel


# def exists(val):
#     return val is not None


# # singleton globals

# MODEL = None
# TOKENIZER = None
# BERT_MODEL_DIM = 768


# # def get_tokenizer():
# #     global TOKENIZER
# #     if not exists(TOKENIZER):
# #         TOKENIZER = torch.hub.load('huggingface/pytorch-transformers', 'tokenizer', 'bert-base-cased')
# #     return TOKENIZER

# def get_tokenizer():
#     global TOKENIZER
#     if TOKENIZER is None:
#         TOKENIZER = AutoTokenizer.from_pretrained(
#             "bert-base-cased", use_fast=True
#         )
#     return TOKENIZER



# def get_bert():
#     global MODEL
#     if not exists(MODEL):
#         MODEL = torch.hub.load('huggingface/pytorch-transformers', 'model', 'bert-base-cased')
#         if torch.cuda.is_available():
#             MODEL = MODEL.cuda()

#     return MODEL


# # tokenize

# def tokenize(texts, add_special_tokens=True):
#     if not isinstance(texts, (list, tuple)):
#         texts = [texts]

#     tokenizer = get_tokenizer()

#     encoding = tokenizer.batch_encode_plus(
#         texts,
#         add_special_tokens=add_special_tokens,
#         padding=True,
#         return_tensors='pt'
#     )

#     token_ids = encoding.input_ids
#     return token_ids


# # embedding function

# @torch.no_grad()
# def bert_embed(
#         token_ids,
#         return_cls_repr=False,
#         eps=1e-8,
#         pad_id=0.
# ):
#     model = get_bert()
#     mask = token_ids != pad_id

#     if torch.cuda.is_available():
#         token_ids = token_ids.cuda()
#         mask = mask.cuda()

#     outputs = model(
#         input_ids=token_ids,
#         attention_mask=mask,
#         output_hidden_states=True
#     )

#     hidden_state = outputs.hidden_states[-1]

#     if return_cls_repr:
#         return hidden_state[:, 0]  # return [cls] as representation

#     if not exists(mask):
#         return hidden_state.mean(dim=1)

#     mask = mask[:, 1:]  # mean all tokens excluding [cls], accounting for length
#     mask = rearrange(mask, 'b n -> b n 1')

#     numer = (hidden_state[:, 1:] * mask).sum(dim=1)
#     denom = mask.sum(dim=1)
#     masked_mean = numer / (denom + eps)
#     return masked_mean
