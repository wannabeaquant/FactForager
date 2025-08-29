from roberta import DebertaV2Tokenizer, DebertaV2Model

tokenizer = DebertaV2Tokenizer.from_pretrained('microsoft/deberta-v3-base')
model = DebertaV2Model.from_pretrained('microsoft/deberta-v3-base')

print("Model loaded successfully!")
print(f"Model config: {model.config}")