import torch
import config

from arc.load_model import load_model_tokenizer, load_model_tokenizer_from_path

model, tokenizer = load_model_tokenizer_from_path(config.model_save_path)

chv_text = "Мӗнле пулсан та, икӗ компасран пӗри ҫӗмӗрӗлчӗ, ӑна тӳрлетме май ҫук."

model_inputs = tokenizer(chv_text, return_tensors = 'pt', padding = True, truncation = True, max_length=config.max_length)

inputs = {key: value.to(config.device) for key, value in model_inputs.items()}

with torch.no_grad():
        translated_tokens = model.generate(**inputs,
                                    max_length=config.max_length,
                                    early_stopping=True,
                                    num_beams=4)
        #print(translated_tokens)

translated_text = tokenizer.decode(translated_tokens[0], skip_special_tokens=True)

print("chv: ", chv_text)
print("ru_text: ", translated_text)