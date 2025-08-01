from arc.load_model import load_model_tokenizer
from arc.dataset import load_data, tokenize_data

import config

def save_model(model, tokenizer, path):

    model.save_pretrained(path) 

    tokenizer.save_pretrained(path) 