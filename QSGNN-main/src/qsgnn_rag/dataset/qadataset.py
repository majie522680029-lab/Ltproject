import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import json

class QADataset(Dataset):
    def __init__(self, queries, gold_passages):
        self.queries = queries
        self.gold_passages = gold_passages
        assert len(self.queries) == len(gold_passages)

    def __len__(self):
        return len(self.queries)
    
    def pad_list(self, raw_list, max_length=30, pad_value="NULL:PAD"):
        padded_list = []
        padded_mask = []

        if len(raw_list) < max_length:
            num_padding = max_length - len(raw_list)
            padded_list = raw_list + [pad_value] * num_padding
            padded_mask = [0] * len(raw_list) + [1] * num_padding
                
        else:
            padded_mask = [0] * max_length
            padded_list = raw_list[:max_length]

        return padded_list, padded_mask
    
    def __getitem__(self, idx):
        query = self.queries[idx]
        gold_docs = self.gold_passages[idx]
        padded_gold_docs, padded_mask = self.pad_list(gold_docs)

        return query, padded_gold_docs, padded_mask