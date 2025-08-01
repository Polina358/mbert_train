import config
import os
from datetime import datetime
import json
from datasets import load_dataset, DatasetDict

def load_data(count):
    data = load_dataset("alexantonov/chuvash_russian_parallel", split = f"train[0:{count}]")
    train_testvalid = data.train_test_split(test_size=0.2)
    test_valid = train_testvalid['test'].train_test_split(test_size=0.5)
    data = DatasetDict({
        'train': train_testvalid['train'],
        'test': test_valid['test'],
        'valid': test_valid['train']})
    return data

data = load_data(config.dataset_row_count)

print(data)
    
for split in ['train', 'test', 'valid']:
    list_of_dicts = [{'chv': example['chv'], 'ru': example['ru']} for example in data[split]]

    with open(f'{config.data_path}/{split}.json', 'w', encoding='utf-8') as json_file:
        json.dump(list_of_dicts, json_file, ensure_ascii=False, indent=4) 