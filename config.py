import os
import torch

base_dir = os.path.dirname(os.path.realpath(__file__))
project_dir = os.path.dirname(base_dir)

model_save_path = os.path.join(project_dir, 'mbert_chv_ru_50epoch/')

device = "cuda" if torch.cuda.is_available() else "cpu"

model_name = "bert-base-multilingual-cased"

data_path = 'data'
train_path = os.path.join(data_path, 'train.json')
test_path = os.path.join(data_path, 'test.json')
#valid_path = os.path.join(data_path, 'valid.json')

valid_path = 'eval.json'

sample_size = 100

split = 0.2

dataset_row_count = 120000

max_length = 128

learning_rate = 5e-5

num_epoch = 50 

save_strategy = "epoch"

batch_size_train = 32 

batch_size_eval = 16

batch_size_test_translation = 2

weight_decay = 0.01

save_total_limits = 2

logging_steps = 500

use_FP16 = torch.cuda.is_available()

training_arguments = {
    "output_dir": model_save_path,
    "eval_strategy": "epoch",
    "learning_rate": learning_rate,
    "per_device_train_batch_size": batch_size_train,
    "per_device_eval_batch_size": batch_size_eval,
    "num_train_epochs": num_epoch,
    "weight_decay": weight_decay,
    "save_strategy": save_strategy,
    "save_total_limit": save_total_limits,
    "logging_dir": "./logs",
    "logging_steps": logging_steps,
    "fp16": use_FP16
}