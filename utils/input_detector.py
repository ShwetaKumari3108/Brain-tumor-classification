import mimetypes

def detect_input_type(file_path):
    mime, _ = mimetypes.guess_type(file_path)

    if mime is None:
        raise ValueError("Cannot detect file type")

    if mime.startswith("image"):
        return "image"
    elif mime.startswith("text"):
        return "text"
    else:
        raise ValueError("Unsupported input type")
