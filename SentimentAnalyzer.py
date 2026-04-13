import torch
from transformers import DistilBertForSequenceClassification, DistilBertTokenizer

#Load model and tokenzier directly
model_name = "distilbert-base-uncased-finetuned-sst-2-english"
tokenizer = DistilBertTokenizer.from_pretrained(model_name)
model = DistilBertForSequenceClassification.from_pretrained(model_name)

# move to gpu if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
model.eval()

# Label map for SST-2 ( 0: negative, 1: positive)

id2label = {0: "negative", 1: "positive"}

sentences = [
    "The model achieved state-of-the-art results on every benchmark.",
    "Training was painfully slow and consumed enormous GPU resources.",
    "The paper presents a clear and elegant solution to a hard problem.",
    "Experimental results were disappointing and below our expectations.",
    "I thoroughly enjoyed reading this well-structured research paper.",
    "The proposed method fails to generalise to out-of-domain data.",
    "This is a fantastic breakthrough in natural language understanding.",
    "The ablation study was poorly designed and hard to interpret.",
    "The code is clean, well-documented, and easy to reproduce.",
    "Unfortunately, the approach introduces too much computational overhead."
    ]
#tokenize and predict sentiment for each sentence
inputs = tokenizer(
    sentences,
    return_tensors="pt",
    padding=True,
    truncation=True,
    max_length=512
)
inputs = {k: v.to(device) for k, v in inputs.items()}

#Run inference
with torch.no_grad():
    outputs = model(**inputs)

# outputs.logits shape is (batch_size, num_labels)
logits = outputs.logits

# Convert raw logits to probabilities using softmax
probs = torch.softmax(logits, dim=-1)

#pick the highest probability label for each sentence
predicted_labels = torch.argmax(probs, dim=-1)

#print results
print("===Sentiment Analysis Results===")
for i, ( sentence, pred_id, prob) in enumerate(zip(sentences, predicted_labels, probs)):
    label = id2label[pred_id.item()]
    confidence = prob[pred_id].item()
    bar = "█" * int(confidence * 20)  # Simple bar visualization

    print(f"{i+1}. {sentence}\n   Sentiment: {label} ({confidence:.2f}) {bar}\n")
    print()
