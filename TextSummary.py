from transformers import BartForConditionalGeneration, BartTokenizer

# Load model and tokenizer directly
model_name = "facebook/bart-large-cnn"
tokenizer = BartTokenizer.from_pretrained(model_name)
model = BartForConditionalGeneration.from_pretrained(model_name)

# Paste the text you want to summarize here
text = """
Deep learning has fundamentally transformed the field of natural language processing.
Large language models trained on massive text corpora have demonstrated remarkable
capabilities across a wide range of tasks, including text generation, translation,
question answering, and code synthesis. Transfer learning via pre-training and
fine-tuning has become the dominant paradigm, allowing models to achieve
state-of-the-art results with relatively little task-specific data. Despite these
advances, challenges remain around interpretability, factual accuracy, computational
efficiency, and alignment with human values. Recent work has focused on instruction
tuning and reinforcement learning from human feedback (RLHF) as promising directions
for building more reliable and helpful models.
"""

# Tokenize and generate summary
inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=1024)
summary_ids = model.generate(inputs["input_ids"], max_length=130, min_length=30, do_sample=False)

result = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
print("===Summary===", result)
