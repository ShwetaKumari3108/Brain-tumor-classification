def explain_image(class_name, confidence):
    return f"The model detected key visual regions and classified the image as '{class_name}' with {confidence:.2f} confidence."

def explain_text(segment, label):
    return f"The text segment was classified as '{label}' based on learned language patterns."
