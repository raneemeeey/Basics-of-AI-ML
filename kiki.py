import os
os.environ["USE_TF"] = "0"
os.environ["TRANSFORMERS_NO_TF"] = "1"

import cv2
from PIL import Image
from transformers import (
    BlipProcessor,
    BlipForConditionalGeneration,
    pipeline
)

video_path = r"C:\Users\97155\OneDrive\Desktop\11\video.mp4"

print("Loading BLIP model...")

processor = BlipProcessor.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)

model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)

print("Loading summarizer...")

summarizer = pipeline(
    "summarization",
    model="sshleifer/distilbart-cnn-12-6",
    framework="pt"
)

cap = cv2.VideoCapture(video_path)

fps = int(cap.get(cv2.CAP_PROP_FPS))
frame_interval = max(fps * 2, 1)

captions = []
frame_number = 0

print("Processing video...")

while True:
    ret, frame = cap.read()

    if not ret:
        break

    if frame_number % frame_interval == 0:

        image = Image.fromarray(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        )

        inputs = processor(
            image,
            return_tensors="pt"
        )

        output = model.generate(**inputs)

        caption = processor.decode(
            output[0],
            skip_special_tokens=True
        )

        captions.append(caption)

        print(f"Frame {frame_number}: {caption}")

    frame_number += 1

cap.release()

if len(captions) == 0:
    print("No frames processed.")
    exit()

all_text = ". ".join(captions)

print("\nGenerating summary...\n")

if len(all_text) > 1000:
    all_text = all_text[:1000]

summary = summarizer(
    all_text,
    max_length=80,
    min_length=20,
    do_sample=False
)

print("\n========== VIDEO SUMMARY ==========")
print(summary[0]["summary_text"])