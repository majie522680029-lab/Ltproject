import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import json

class QSGNNDataset(Dataset):
    def __init__(self, root_dir: str = "reproduce/dataset", dataset_name: List[str] = ["sample"]):
        self.root_dir = root_dir
        self.data = []
        self.loaded_dataset_info = []

        for item in dataset_name:
            data_path = os.path.join(self.root_dir, item + ".json")
            if os.path.exists(data_path):
                data_list = json.load(open(data_path, "r"))
                self.data += data_list
                self.loaded_dataset_info.append([dataset_name, len(data_list)])

        assert len(self.data) == sum([item[1] for item in self.loaded_dataset_info])

    def get_dataset_name(self, idx):
        assert idx < sum([item[1] for item in self.loaded_dataset_info])
        pos = 0
        for data_info_item in self.loaded_dataset_info:
            if pos + data_info_item[1] > idx:
                return data_info_item[0]
            else:
                pos += data_info_item[1]

    def get_gold_doc(self, sample, dataset_name) -> List[str]: 
        if 'supporting_facts' in sample:  # hotpotqa, 2wikimultihopqa
            gold_title = set([item[0] for item in sample['supporting_facts']])
            gold_title_and_content_list = [item for item in sample['context'] if item[0] in gold_title]
            if dataset_name.startswith('hotpotqa'):
                gold_doc = [item[0] + '\n' + ''.join(item[1]) for item in gold_title_and_content_list]
            else:
                gold_doc = [item[0] + '\n' + ' '.join(item[1]) for item in gold_title_and_content_list]
        elif 'contexts' in sample:
            gold_doc = [item['title'] + '\n' + item['text'] for item in sample['contexts'] if item['is_supporting']]
        else:
            assert 'paragraphs' in sample, "`paragraphs` should be in sample, or consider the setting not to evaluate retrieval"
            gold_paragraphs = []
            for item in sample['paragraphs']:
                if 'is_supporting' in item and item['is_supporting'] is False:
                    continue
                gold_paragraphs.append(item)
            gold_doc = [item['title'] + '\n' + (item['text'] if 'text' in item else item['paragraph_text']) for item in gold_paragraphs]
        return gold_doc

    def __len__(self):
        return len(data)
    
    def __getitem__(self, idx):
        query = self.data[idx]['question']

        dataset_name = self.get_dataset_name(idx)
        gold_docs = self.get_gold_doc(self.data[idx], dataset_name)

        return query, gold_docs