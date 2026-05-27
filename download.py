from transformers import AutoTokenizer, AutoModelForSequenceClassification

# 1. Download from the hub (requires internet once)
model_name = "indobenchmark/indobert-base-p1"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

# 2. Save to a local folder on your server
tokenizer.save_pretrained("./local_indobert")
model.save_pretrained("./local_indobert")

