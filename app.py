import os
from utils.input_detector import detect_input_type
from pipelines.image_pipeline import image_pipeline
from pipelines.text_pipeline import text_pipeline

def main(file_path):
    if not os.path.exists(file_path):
        print("❌ File does not exist")
        return

    input_type = detect_input_type(file_path)

    print(f"\nDetected input type: {input_type.upper()}")

    if input_type == "image":
        result = image_pipeline(file_path)

        print("\n🔍 IMAGE ANALYSIS RESULT")
        print(f"Segmented Area (pixels): {result['segmented_pixels']}")
        print(f"Predicted Class: {result['predicted_class']}")
        print(f"Confidence: {result['confidence']:.2f}")

    elif input_type == "text":
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()

        results = text_pipeline(text)

        print("\n🔍 TEXT ANALYSIS RESULT")
        for r in results:
            print(f"- Segment: {r['segment']}")
            print(f"  Label: {r['label']}")
            print(f"  Explanation: {r['explanation']}\n")

if __name__ == "__main__":
    path = input("📂 Enter path of image/text file: ")
    main(path)
