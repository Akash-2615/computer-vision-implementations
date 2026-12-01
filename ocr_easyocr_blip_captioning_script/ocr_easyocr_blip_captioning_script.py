import os
from pathlib import Path
import torch
import easyocr
import matplotlib.pyplot as plt
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "ocr_easyocr_blip_captioning_script_input"
OUTPUT_DIR = BASE_DIR / "ocr_easyocr_blip_captioning_script_output"

def load_image(image_path):
    """Loads an image from the specified path."""
    try:
        image = Image.open(image_path).convert('RGB')
        return image
    except Exception as e:
        print(f"Error loading image: {e}")
        return None

def extract_text(image_path):
    """Extracts text from an image using EasyOCR."""
    print("Loading EasyOCR...")
    # Initialize the reader. It supports over 80 languages; 'en' is for English.
    # GPU acceleration is enabled if available (CUDA or MPS).
    reader = easyocr.Reader(['en'], gpu=torch.cuda.is_available() or torch.backends.mps.is_available())
    
    print("Extracting text...")
    results = reader.readtext(image_path)
    
    extracted_text = []
    for (bbox, text, prob) in results:
        extracted_text.append(f"{text} (Confidence: {prob:.2f})")
    
    return extracted_text

def generate_caption(image):
    """Generates a caption for the given image using BLIP model."""
    print("Loading Image Captioning Model (BLIP)...")
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    
    # Use MPS if on Mac (Apple Silicon), or CUDA, or fallback to CPU
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")
    model.to(device)
    
    inputs = processor(image, return_tensors="pt").to(device)
    
    print("Generating caption...")
    out = model.generate(**inputs, max_new_tokens=50)
    caption = processor.decode(out[0], skip_special_tokens=True)
    return caption

def process_image(image_path):
    """Integrates OCR and Image Captioning for a given image."""
    print(f"\n--- Processing {image_path} ---")
    image = load_image(image_path)
    if image is None:
        return
    
    # 1. Generate Caption (NLP + CV)
    caption = generate_caption(image)
    print(f"\nGenerated Caption: {caption}\n")
    
    # 2. Extract Text (OCR)
    text_results = extract_text(image_path)
    if text_results:
        print("Extracted Text:")
        for t in text_results:
            print(f" - {t}")
    else:
        print("No text found in the image.")
    
    # 3. Display Image with Caption
    plt.figure(figsize=(10, 8))
    plt.imshow(image)
    plt.title(f"Caption: {caption}")
    plt.axis('off')
    # Save the output instead of displaying to avoid blocking the agent
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    input_name = os.path.basename(image_path)
    suffix = input_name.split("_input_", 1)[-1] if "_input_" in input_name else input_name
    output_filename = OUTPUT_DIR / f"ocr_easyocr_blip_captioning_script_output_{suffix}"
    plt.savefig(output_filename)
    print(f"\nSaved annotated image to {output_filename}")

if __name__ == "__main__":
    # Test with one of the available images in the input directory
    test_image = INPUT_DIR / "ocr_easyocr_blip_captioning_script_input_landmark.jpeg"
    if test_image.exists():
        process_image(str(test_image))
    else:
        print(f"Test image '{test_image}' not found.")
