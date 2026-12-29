import tiktoken
import csv
import torch

from models import BigramLanguageModel

with open('data/output.txt','r',encoding='utf-8') as f:
    text = f.read()

# enc = tiktoken.encoding_for_model('gpt-4')
enc = tiktoken.get_encoding('gpt2')
text = enc.encode(text)

total_length = len(text)
train_data = text[:int(total_length*0.8)]
test_data = text[int(total_length*0.8):]

train_data = torch.tensor(train_data) 
test_data = torch.tensor(test_data)

# train_data = train_data.split(128)
# test_data = test_data.split(128)


m = BigramLanguageModel(enc.n_vocab)

out = m(train_data[0], train_data[0])

tokens = out.argmax(dim=-1).flatten()
tokens = tokens.cpu().tolist()

print(enc.decode(tokens))

