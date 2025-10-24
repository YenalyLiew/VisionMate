from transformers import BlipProcessor, BlipForConditionalGeneration

if __name__ == "__main__":
    print("Downloading BLIP processor...")
    blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-large")

    print("Downloading BLIP model...")
    blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-large")

    print("Model pre-downloaded successfully.")
