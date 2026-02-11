from models.text_classification import TextClassifier

texts = ["I love this product", "This is bad"]
labels = ["positive", "negative"]

model = TextClassifier()
model.train(texts, labels)

print("Text classification training completed")
