from unsloth import FastVisionModel # FastLanguageModel for LLMs
import torch
import glob
import os

from datasets import Dataset, Image
from unsloth.trainer import UnslothVisionDataCollator

from trl import SFTTrainer, SFTConfig
import csv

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

model = FastVisionModel.get_peft_model(
    model,
    finetune_vision_layers     = True, # False if not finetuning vision layers
    finetune_language_layers   = True, # False if not finetuning language layers
    finetune_attention_modules = True, # False if not finetuning attention layers
    finetune_mlp_modules       = True, # False if not finetuning MLP layers

    r = 16,           # The larger, the higher the accuracy, but might overfit
    lora_alpha = 16,  # Recommended alpha == r at least
    lora_dropout = 0,
    bias = "none",
    random_state = 3407,
    use_rslora = False,  # We support rank stabilized LoRA
    loftq_config = None, # And LoftQ
    # target_modules = "all-linear", # Optional now! Can specify a list if needed
)


path_to_raw_images = '.../for_train/dates'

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
ds_train = [convert_to_conversation(sample, instruction) for sample in ds]


FastVisionModel.for_training(model) # Enable for training!

trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    data_collator = UnslothVisionDataCollator(model, tokenizer, resize=512), # Must use!
    train_dataset = ds_train,
    args = SFTConfig(
        per_device_train_batch_size = 8,
        gradient_accumulation_steps = 4,
        warmup_steps = 5,
        # max_steps = 30,
        num_train_epochs = 3, # Set this instead of max_steps for full training runs
        learning_rate = 2e-4,
        logging_steps = 1,
        optim = "adamw_8bit",
        weight_decay = 0.001,
        lr_scheduler_type = "linear",
        seed = 3407,
        output_dir = "outputs",
        report_to = "none",     # For Weights and Biases

        # You MUST put the below items for vision finetuning:
        remove_unused_columns = False,
        dataset_text_field = "",
        dataset_kwargs = {"skip_prepare_dataset": True},
        max_length = 1024,
    ),
)

trainer_stats = trainer.train()

model.save_pretrained("lora_model")  # Local saving
tokenizer.save_pretrained("lora_model")

