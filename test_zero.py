import glob
import json
import os
import csv
import torch
import time
from unsloth import FastVisionModel
from datasets import Dataset, Image
import Levenshtein

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

def evaluate_on_test_set(model, tokenizer, test_dataset, device="cuda"):
    model.eval()
    results = []

    for i, sample in enumerate(test_dataset, start=1):
        s = time.time()
        image = sample["messages"][0]["content"][1]["image"]
        prompt_text = sample["messages"][0]["content"][0]["text"]

        messages = [
            {"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": prompt_text}
            ]}
        ]

        input_text = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
        inputs = tokenizer(
            image,
            input_text,
            add_special_tokens=False,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=1024,
                use_cache=True,
                temperature=1.0,
                do_sample=False,
                min_p=0.1,
            )

        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        ground_truth = sample["messages"][1]["content"][0]["text"]

        n_stop = generated_text.find("assistant\n")
        if n_stop > 0:
            generated_text = generated_text[(n_stop + len("assistant\n")):]

        results.append({
            "ground_truth": ground_truth,
            "generated   ": generated_text,
            "acc": (ground_truth==generated_text),
            "levenshtein": Levenshtein.distance(ground_truth, generated_text),
        })
        print(f"Обработан тестовый снимок {i}: время обработки: {round(time.time()-s, 2)}")

    return results

def convert_to_conversation(sample, instruction):
    conversation = [
        { "role": "user",
          "content" : [
            {"type" : "text",  "text"  : instruction},
            {"type" : "image", "image" : sample["image"]} ]
        },
        { "role" : "assistant",
          "content" : [
            {"type" : "text",  "text"  : sample["text"]} ]
        },
    ]
    return { "messages" : conversation }


model, tokenizer = FastVisionModel.from_pretrained(
    "unsloth/Qwen3-VL-2B-Instruct-unsloth-bnb-4bit",
    load_in_4bit = True, # Use 4bit to reduce memory use. False for 16bit LoRA.
    use_gradient_checkpointing = "unsloth", # True or "unsloth" for long context
)
FastVisionModel.for_inference(model)

path_to_raw_images = '.../for_train/dates_val'

ds_images = glob.glob(path_to_raw_images+'/*.jpg')

ds_images = ds_images
bnames = [os.path.basename(f) for f in ds_images]

lab_csv_path = os.path.join(path_to_raw_images, 'labels.csv')

texts = {}
with open(lab_csv_path, 'r') as f:
    reader = csv.reader(f)
    next(reader)
    for row in reader:
        texts[row[0]] = row[1]

text_sort = []
for row in bnames:
    text_sort.append(texts[row])



ds = Dataset.from_dict({"image":ds_images, "text":text_sort}).cast_column("image", Image())

instruction = "Распознай текст на изображении."
ds_test = [convert_to_conversation(sample, instruction) for sample in ds]

eval_results = evaluate_on_test_set(model, tokenizer, ds_test)


with open("evaluation_results_zero.csv", "w", encoding="utf-8") as f:
    csv_writer = csv.writer(f)
    for row in eval_results:
        csv_writer.writerow(row.values())


