from statistics import mean

from scipy import stats
from myUtils import *
# from utils import *
from trl import SFTConfig, SFTTrainer
import argparse
import random
from multiprocessing import cpu_count
from datasets import load_dataset
from peft import LoraConfig
import csv
import sys
import re
from transformers import AutoModelForCausalLM, TrainerCallback
from peft import PeftModelForCausalLM


def _train_(args, tokenizer, llm):
    
    # train_dataset = load_dataset('text', data_files={"train":f'{args.train_file}',"test":f'{args.dev_file}'})
    train_dataset = load_dataset(
        'text', data_files={"train": f'{args.training_file}'})
    if torch.cuda.device_count() > 1:
        # DataParallel gathers the training output tensors; a generation cache is unnecessary.
        llm.config.use_cache = False
    training_args = SFTConfig(
        do_eval=False,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        dataloader_pin_memory=torch.cuda.is_available(),
        num_train_epochs=args.epochs,
        max_length=args.max_seq_length,
        logging_strategy="steps",
        output_dir=args.output_dir,
        per_device_eval_batch_size=args.batch_size,  # originally set to 8
        per_device_train_batch_size=args.batch_size,  # originally set to 8
        gradient_accumulation_steps=getattr(args, "grad_accum", 1),
        save_strategy="epoch",
        save_only_model=True,
        # None keeps every epoch (previous behaviour). A limit is essential on a small disk:
        # these runs are full SFT, so each saved epoch is a complete model (~2.4GB for 1B,
        # ~8GB for 4B).
        save_total_limit=getattr(args, "save_total_limit", None),
        learning_rate=args.lr,
        log_level="info",
        logging_steps=20,
        seed=args.seed,
        report_to="none"
    )
    peft_config = LoraConfig(
        r=64,
        lora_alpha=16,
        lora_dropout=0.1,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )

    if getattr(args, "use_lora", False) or "8b" in args.llm or "mistral" in args.llm:
        print(args.llm)
        print("using peft!!!!!")
        trainer = SFTTrainer(
            model=llm,
            processing_class=tokenizer,
            # tokenizer=tokenizer,
            train_dataset=train_dataset["train"],
            # eval_dataset=train_dataset["test"],
            peft_config=peft_config,
            args=training_args,
        )
    else:
        trainer = SFTTrainer(
            model=llm,
            processing_class=tokenizer,
            # tokenizer=tokenizer,
            train_dataset=train_dataset["train"],
            # eval_dataset=train_dataset["test"],
            args=training_args
        )
    if getattr(args, "require_cuda", False):
        if trainer.accelerator.device.type != "cuda":
            raise RuntimeError("Trainer did not select CUDA")
        print(f"Training with {training_args.n_gpu} GPU(s), batch {training_args.train_batch_size}", flush=True)
    result = trainer.train()
    trainer.save_metrics("train", result.metrics)





