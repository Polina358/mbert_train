import json
from datasets import Dataset

'''
загрузка датасета из json файла
'''
def load_data(json_file):
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return Dataset.from_list(data)

'''
токенизация
'''
def tokenize_data(dataset, tokenizer, max_length):
    def preprocess_function(examples):
        model_inputs = tokenizer(examples["chv"], max_length=max_length, truncation=True, padding="max_length")
        labels = tokenizer(examples["ru"], max_length=max_length, truncation=True, padding="max_length")
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    return dataset.map(preprocess_function, batched=True)