from pathlib import Path

import torch
from transformers import AutoTokenizer, T5ForConditionalGeneration


def run_finetuned_t5_inference(
    test_records,
    model_checkpoint: str | Path,
):
    model_checkpoint = Path(model_checkpoint)

    tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)
    model = T5ForConditionalGeneration.from_pretrained(model_checkpoint)

    model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    predictions = []

    print(f"Running T5 inference on {len(test_records)} sentences...")

    for i, record in enumerate(test_records):
        prompt = "grammar: " + record.source_text

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=256,
        )

        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_length=256,
                num_beams=4,
            )

        prediction = tokenizer.decode(
            outputs[0],
            skip_special_tokens=True,
        )

        predictions.append(prediction)

        if (i + 1) % 100 == 0:
            print(f"T5 inference: {i + 1}/{len(test_records)}")

    return predictions
