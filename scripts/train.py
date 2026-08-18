#!/usr/bin/env python3
"""
Training Script for LLM Fine-tuning Pipeline
Supports QLoRA and full fine-tuning for Mistral models.
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from transformers import DataCollatorForLanguageModeling
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer
from datasets import Dataset as HFDataset
import bitsandbytes as bnb


class TrainingConfig:
    """Configuration for training."""

    def __init__(
        self,
        model_name: str = "mistralai/Mistral-7B-v0.1",
        method: str = "qlora",
        batch_size: int = 4,
        epochs: int = 3,
        learning_rate: float = 2e-5,
        max_seq_length: int = 512,
        lora_rank: int = 64,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        gradient_accumulation_steps: int = 4,
        warmup_steps: int = 100,
        output_dir: str = "models/outputs",
        checkpoint_dir: str = "models/checkpoints",
        logging_dir: str = "logs",
        save_steps: int = 1000,
        save_total_limit: int = 2,
        logging_steps: int = 100,
    ):
        self.model_name = model_name
        self.method = method
        self.batch_size = batch_size
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.max_seq_length = max_seq_length
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.warmup_steps = warmup_steps
        self.output_dir = Path(output_dir)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.logging_dir = Path(logging_dir)
        self.save_steps = save_steps
        self.save_total_limit = save_total_limit
        self.logging_steps = logging_steps


class TrainingDataset(Dataset):
    """Custom dataset for training."""

    def __init__(self, data: List[Dict[str, Any]], tokenizer, max_length: int = 512):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = self.data[idx]["text"]
        
        tokenized = self.tokenizer(
            text,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        
        return {
            "input_ids": tokenized["input_ids"].squeeze(),
            "attention_mask": tokenized["attention_mask"].squeeze(),
            "labels": tokenized["input_ids"].squeeze(),
        }


class LLMTrainer:
    """Main training class for LLM fine-tuning."""

    def __init__(self, config: TrainingConfig, data_path: str, dry_run: bool = False):
        self.config = config
        self.data_path = Path(data_path)
        self.dry_run = dry_run
        self.tokenizer = None
        self.model = None
        self.trainer = None

        # Ensure directories exist
        if not dry_run:
            self.config.output_dir.mkdir(parents=True, exist_ok=True)
            self.config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            self.config.logging_dir.mkdir(parents=True, exist_ok=True)

    def log(self, message: str, level: str = "INFO") -> None:
        """Log messages with timestamp and level."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{timestamp}] [{level}] {message}")

    def load_tokenizer(self) -> None:
        """Load and configure tokenizer."""
        self.log(f"Loading tokenizer for {self.config.model_name}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"
        
        self.log("Tokenizer loaded successfully")

    def load_data(self) -> HFDataset:
        """Load training data from various formats."""
        self.log(f"Loading data from {self.data_path}")
        
        data_files = list(self.data_path.glob("*.jsonl")) + \
                     list(self.data_path.glob("*.json")) + \
                     list(self.data_path.glob("*.txt"))
        
        if not data_files:
            raise ValueError(f"No data files found in {self.data_path}")
        
        all_data = []
        for data_file in data_files:
            self.log(f"Loading {data_file.name}")
            
            if data_file.suffix == ".jsonl":
                with open(data_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        record = json.loads(line)
                        if 'text' in record:
                            all_data.append({'text': record['text']})
            elif data_file.suffix == ".json":
                with open(data_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        for item in data:
                            if isinstance(item, dict) and 'text' in item:
                                all_data.append({'text': item['text']})
            elif data_file.suffix == ".txt":
                with open(data_file, 'r', encoding='utf-8') as f:
                    text = f.read()
                    if text.strip():
                        all_data.append({'text': text})
        
        self.log(f"Loaded {len(all_data)} data samples")
        return HFDataset.from_list(all_data)

    def load_model(self) -> None:
        """Load the base model."""
        self.log(f"Loading model {self.config.model_name}")
        
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
        
        # Prepare for QLoRA
        if self.config.method == "qlora":
            self.model = prepare_model_for_kbit_training(self.model)
        
        self.log("Model loaded successfully")

    def setup_qlora(self) -> None:
        """Setup QLoRA configuration."""
        self.log("Setting up QLoRA")
        
        lora_config = LoraConfig(
            r=self.config.lora_rank,
            lora_alpha=self.config.lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_dropout=self.config.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
        )
        
        self.model = get_peft_model(self.model, lora_config)
        self.log(f"QLoRA configured with rank={self.config.lora_rank}")

    def setup_training_args(self) -> TrainingArguments:
        """Setup training arguments."""
        return TrainingArguments(
            output_dir=str(self.config.output_dir),
            num_train_epochs=self.config.epochs,
            per_device_train_batch_size=self.config.batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            learning_rate=self.config.learning_rate,
            warmup_steps=self.config.warmup_steps,
            logging_dir=str(self.config.logging_dir),
            logging_steps=self.config.logging_steps,
            save_strategy="steps",
            save_steps=self.config.save_steps,
            save_total_limit=self.config.save_total_limit,
            evaluation_strategy="no",
            report_to="tensorboard",
            load_best_model_at_end=False,
            ddp_find_unused_parameters=False,
            fp16=True,
            bf16=False,
        )

    def train(self) -> None:
        """Run the training pipeline."""
        self.log("Starting training pipeline")
        self.log(f"Method: {self.config.method}")
        self.log(f"Model: {self.config.model_name}")
        self.log(f"Batch size: {self.config.batch_size}")
        self.log(f"Epochs: {self.config.epochs}")
        self.log(f"Max sequence length: {self.config.max_seq_length}")
        
        # Load components
        self.load_tokenizer()
        dataset = self.load_data()
        self.load_model()
        
        # Setup training method
        if self.config.method == "qlora":
            self.setup_qlora()
        
        # Tokenize dataset
        def tokenize_function(examples):
            return self.tokenizer(
                examples["text"],
                max_length=self.config.max_seq_length,
                truncation=True,
                padding="max_length",
            )
        
        tokenized_dataset = dataset.map(
            tokenize_function,
            batched=True,
            remove_columns=["text"],
        )
        
        # Setup training arguments
        training_args = self.setup_training_args()
        
        # Create data collator
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False,
        )
        
        # Create trainer
        self.trainer = SFTTrainer(
            model=self.model,
            train_dataset=tokenized_dataset,
            peft_config=None if self.config.method != "qlora" else self.model.peft_config,
            args=training_args,
            data_collator=data_collator,
            dataset_text_field="text",
            max_seq_length=self.config.max_seq_length,
        )
        
        # Start training
        self.log("Starting training...")
        if not self.dry_run:
            self.trainer.train()
            self.log("Training completed!")
            
            # Save model
            output_path = self.config.output_dir / f"{self.config.model_name.replace('/', '_')}_finetuned"
            self.trainer.model.save_pretrained(str(output_path))
            self.tokenizer.save_pretrained(str(output_path))
            self.log(f"Model saved to {output_path}")
        else:
            self.log("Dry run - training skipped")

    def run(self) -> None:
        """Run the complete training process."""
        try:
            # Check CUDA
            if not torch.cuda.is_available():
                self.log("CUDA not available! Training requires GPU.", "ERROR")
                sys.exit(1)
            
            self.log(f"CUDA available: {torch.cuda.is_available()}")
            self.log(f"CUDA device count: {torch.cuda.device_count()}")
            
            self.train()
            
        except Exception as e:
            self.log(f"Training failed: {e}", "ERROR")
            import traceback
            traceback.print_exc()
            sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="Train LLM models with QLoRA or full fine-tuning",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # QLoRA training
  python train.py --model mistralai/Mistral-7B-v0.1 --method qlora --batch_size 4 --epochs 3

  # Full fine-tuning (7B only)
  python train.py --model mistralai/Mistral-7B-v0.1 --method full --batch_size 2 --epochs 5

  # With custom data path
  python train.py --model mistralai/Mistral-7B-v0.1 --data_path data/processed/ --method qlora
        """
    )
    parser.add_argument(
        "--model",
        type=str,
        default="mistralai/Mistral-7B-v0.1",
        help="Model name (default: mistralai/Mistral-7B-v0.1)"
    )
    parser.add_argument(
        "--method",
        type=str,
        choices=["qlora", "full"],
        default="qlora",
        help="Training method: qlora or full (default: qlora)"
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default="data/processed/",
        help="Path to processed training data (default: data/processed/)"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Batch size per device (default: 4)"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Number of training epochs (default: 3)"
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=2e-5,
        help="Learning rate (default: 2e-5)"
    )
    parser.add_argument(
        "--max_seq_length",
        type=int,
        default=512,
        help="Maximum sequence length (default: 512)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="models/outputs",
        help="Output directory for trained models (default: models/outputs)"
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default="models/checkpoints",
        help="Directory for training checkpoints (default: models/checkpoints)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run without actually training"
    )

    args = parser.parse_args()

    config = TrainingConfig(
        model_name=args.model,
        method=args.method,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        max_seq_length=args.max_seq_length,
        output_dir=args.output_dir,
        checkpoint_dir=args.checkpoint_dir,
    )

    trainer = LLMTrainer(
        config=config,
        data_path=args.data_path,
        dry_run=args.dry_run,
    )
    
    trainer.run()


if __name__ == "__main__":
    main()
