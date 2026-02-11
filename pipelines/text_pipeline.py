from models.text_segmentation import segment_text
from models.text_classification import TextClassifier
from utils.explainability import explain_text

classifier = TextClassifier()

def text_pipeline(text):
    segments = segment_text(text)
    predictions = classifier.predict(segments)

    results = []
    for seg, pred in zip(segments, predictions):
        results.append({
            "segment": seg,
            "label": pred,
            "explanation": explain_text(seg, pred)
        })

    return results
