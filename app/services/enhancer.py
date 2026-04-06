from PIL import Image, ImageEnhance

def enhance_image(input_path, output_path):
    img = Image.open(input_path)

    # Slight enhancements
    enhancer = ImageEnhance.Contrast(img)
    img = enhancer.enhance(1.2)

    enhancer = ImageEnhance.Sharpness(img)
    img = enhancer.enhance(1.3)

    img.save(output_path, "JPEG")
    return output_path