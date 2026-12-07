from sentence_transformers import SentenceTransformer
from goodreads_text_mining.ml.common import load_dataset

m = SentenceTransformer("all-mpnet-base-v2")
n = [len(m.tokenizer(t, add_special_tokens=True)["input_ids"]) for t in load_dataset()["description"]]
print(sum(x > m.max_seq_length for x in n) / len(n))