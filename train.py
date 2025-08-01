from arc.load_model import load_model_tokenizer
from arc.dataset import load_data, tokenize_data
from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments, DataCollatorForSeq2Seq
from functools import partial
from model_save import save_model

import config

model, tokenizer = load_model_tokenizer(config.model_name)

print('model prepaired!')

train = load_data(config.train_path)
test = load_data(config.test_path)

train_tokenize = tokenize_data(train, tokenizer, config.max_length)
test_tokenize = tokenize_data(test, tokenizer, config.max_length)

print(f"dataset`s length {len(train_tokenize)}")

training_args = Seq2SeqTrainingArguments(**config.training_arguments)

data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    model=model
)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=train_tokenize,
    eval_dataset=test_tokenize,
    data_collator=data_collator
)

trainer.train()

save_model(model, tokenizer, config.model_save_path)