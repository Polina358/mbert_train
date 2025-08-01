from arc.load_model import load_model_tokenizer_from_path
from arc.dataset import load_data, tokenize_data
from datasets import Dataset
from torch.utils.data import DataLoader
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

import config
import random
import torch

model, tokenizer = load_model_tokenizer_from_path(config.model_save_path)

valid_dataset = load_data(config.valid_path)

sample = random.sample(valid_dataset.to_list(), k=config.sample_size)

tokenized_data = tokenize_data(Dataset.from_list(sample), tokenizer, config.max_length)

def collate_fn(batch):
    input_ids = [torch.tensor(item['input_ids']) for item in batch]
    token_type_ids = [torch.tensor(item['token_type_ids']) for item in batch]
    attention_mask = [torch.tensor(item['attention_mask']) for item in batch]
    labels = [item['labels'] for item in batch]

    input_ids = torch.stack(input_ids)
    token_type_ids = torch.stack(token_type_ids)
    attention_mask = torch.stack(attention_mask)

    return {
        'input_ids': input_ids,
        'token_type_ids': token_type_ids,
        'attention_mask': attention_mask,
        'labels': labels
    }

valid_dataloader = DataLoader(tokenized_data, batch_size=config.batch_size_test_translation, collate_fn=collate_fn)

def evaluate_model(model, tokenizer, valid_dataloader):
    model.eval()
    inputs = []
    translation = [] # перевод
    references = [] # исходник
    bleu_scores = [] # метрика
    with torch.no_grad():
        for batch in valid_dataloader:
            input_ids = batch['input_ids']
            attention_mask = batch['attention_mask']
            labels = batch['labels']
            outputs = model.generate(input_ids = input_ids,
                                     attention_mask = attention_mask,
                                     max_length = config.max_length,
                                     early_stopping = True,
                                     num_beams = 4)
            decoded_inputs = tokenizer.batch_decode(input_ids, skip_special_tokens=True)
            decoded_outputs = tokenizer.batch_decode(outputs, skip_special_tokens=True)
            decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
            inputs.extend(decoded_inputs)
            translation.extend(decoded_outputs)
            references.extend(decoded_labels)

            smoothing_function = SmoothingFunction()

            for ref, pred in zip(decoded_labels, decoded_outputs):
                reference_list = ref.split()
                prediction_list = pred.split() 
                bleu_score = sentence_bleu([reference_list], prediction_list, smoothing_function=smoothing_function.method1)
                bleu_scores.append(bleu_score)
    average_bleu_score = sum(bleu_scores) / len(bleu_scores) if bleu_scores else 0

    return translation, references, inputs, bleu_scores, average_bleu_score

translations, references, inputs, bleu_score, avg_bleu_score = evaluate_model(model, tokenizer, valid_dataloader,)

for reference, translation, input, score in zip(references, translations, inputs, bleu_score):
    print(f"chv text: {input}")
    print(f"true ru text: {reference}")
    print(f"pred ru text: {translation}")
    print(f"BLEU score: {score:.4f}")
    print("-" * 50)

print(f"avg BLEU score: {avg_bleu_score:.4f}")