import json

def load_class_names(annotation_file):
    """
    Reads COCO annotation file and returns:
    {class_id: class_name}
    """
    with open(annotation_file, "r") as f:
        data = json.load(f)

    class_map = {}
    for category in data["categories"]:
        class_map[category["id"]] = category["name"]

    return class_map
