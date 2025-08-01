from transformers import BertTokenizer, EncoderDecoderModel
import config

def load_model_tokenizer(model_name):
    model = EncoderDecoderModel.from_encoder_decoder_pretrained(model_name, model_name).to(config.device)
    tokenizer = BertTokenizer.from_pretrained(model_name)

    model.config.eos_token_id = tokenizer.sep_token_id
    model.config.pad_token_id = tokenizer.pad_token_id

    model.config.decoder_start_token_id = tokenizer.cls_token_id
    model.config.vocab_size = model.config.decoder.vocab_size

    model.generation_config.decoder_start_token_id = tokenizer.cls_token_id

    return model, tokenizer

def load_model_tokenizer_from_path(path_to_model):
    model = EncoderDecoderModel.from_pretrained(path_to_model).to(config.device)
    tokenizer = BertTokenizer.from_pretrained(path_to_model)
    return model, tokenizer