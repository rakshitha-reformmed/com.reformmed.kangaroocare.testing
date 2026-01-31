from transformers import CLIPProcessor, CLIPModel


# CLIP model for vector embedding
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

def initialize_clip_model():
    return clip_model

def initialize_clip_processor():
    return clip_processor