#!/usr/bin/env python3
"""
Inference Script for LLM Training Pipeline
Run inference on trained models.
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    GenerationConfig,
)
from peft import PeftModel
from tqdm import tqdm


class ModelLoader:
    """Handles loading trained models for inference."""

    def __init__(self, base_model_name: str, trained_model_path: Optional[str] = None):
        self.base_model_name = base_model_name
        self.trained_model_path = Path(trained_model_path) if trained_model_path else None
        self.tokenizer = None
        self.model = None

    def log(self, message: str, level: str = "INFO") -> None:
        """Log messages with timestamp and level."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{timestamp}] [{level}] {message}")

    def load_tokenizer(self) -> None:
        """Load tokenizer."""
        self.log(f"Loading tokenizer for {self.base_model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.base_model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.log("Tokenizer loaded")

    def load_model(self) -> None:
        """Load base model with optional QLoRA adapter."""
        self.log(f"Loading model {self.base_model_name}")
        
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.base_model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
        
        # Load QLoRA adapter if trained model path is provided
        if self.trained_model_path and self.trained_model_path.exists():
            self.log(f"Loading QLoRA adapter from {self.trained_model_path}")
            self.model = PeftModel.from_pretrained(self.model, str(self.trained_model_path))
            self.log("QLoRA adapter loaded")
        
        self.model.eval()
        self.log("Model loaded and in eval mode")

    def load(self) -> None:
        """Load both tokenizer and model."""
        self.load_tokenizer()
        self.load_model()


class InferenceEngine:
    """Handles inference operations."""

    def __init__(
        self,
        model_loader: ModelLoader,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 50,
        do_sample: bool = True,
    ):
        self.model_loader = model_loader
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.do_sample = do_sample

    def log(self, message: str, level: str = "INFO") -> None:
        """Log messages."""
        self.model_loader.log(message, level)

    def generate(
        self,
        prompt: str,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        do_sample: Optional[bool] = None,
    ) -> str:
        """Generate text from a prompt."""
        generation_config = GenerationConfig(
            max_new_tokens=max_new_tokens or self.max_new_tokens,
            temperature=temperature or self.temperature,
            top_p=top_p or self.top_p,
            top_k=top_k or self.top_k,
            do_sample=do_sample or self.do_sample,
            pad_token_id=self.model_loader.tokenizer.eos_token_id,
            eos_token_id=self.model_loader.tokenizer.eos_token_id,
        )
        
        inputs = self.model_loader.tokenizer(
            prompt,
            return_tensors="pt",
            return_attention_mask=False,
        )
        
        with torch.no_grad():
            outputs = self.model_loader.model.generate(
                **inputs.to(self.model_loader.model.device),
                generation_config=generation_config,
            )
        
        generated_text = self.model_loader.tokenizer.batch_decode(
            outputs[:, inputs.input_ids.shape[1]:],
            skip_special_tokens=True,
        )[0]
        
        return generated_text

    def batch_generate(
        self,
        prompts: List[str],
        batch_size: int = 8,
    ) -> List[str]:
        """Generate text for multiple prompts in batches."""
        results = []
        
        for i in tqdm(range(0, len(prompts), batch_size), desc="Processing batch"):
            batch = prompts[i:i + batch_size]
            batch_results = []
            
            for prompt in batch:
                try:
                    result = self.generate(prompt)
                    batch_results.append(result)
                except Exception as e:
                    self.log(f"Error generating for prompt: {e}", "ERROR")
                    batch_results.append("[ERROR: Generation failed]")
            
            results.extend(batch_results)
        
        return results

    def chat(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: Optional[int] = None,
    ) -> str:
        """Generate a chat response from a list of messages."""
        # Format messages into a prompt
        prompt_parts = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            
            if role == "system":
                prompt_parts.append(f"[SYSTEM]: {content}")
            elif role == "user":
                prompt_parts.append(f"[USER]: {content}")
            elif role == "assistant":
                prompt_parts.append(f"[ASSISTANT]: {content}")
            else:
                prompt_parts.append(f"[{role.upper()}]: {content}")
        
        prompt = "\n".join(prompt_parts) + "\n[ASSISTANT]:"
        
        return self.generate(prompt, max_new_tokens=max_new_tokens)


def main():
    parser = argparse.ArgumentParser(
        description="Run inference on trained LLM models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single prompt
  python infer.py --model mistralai/Mistral-7B-v0.1 --prompt "What is Amazon Redshift?"

  # With trained model
  python infer.py --model mistralai/Mistral-7B-v0.1 --trained_model models/outputs/Mistral-7B-v0.1_finetuned --prompt "What is Redshift?"

  # Interactive mode
  python infer.py --model mistralai/Mistral-7B-v0.1 --interactive

  # Batch mode
  python infer.py --model mistralai/Mistral-7B-v0.1 --batch prompts.json --output responses.json
        """
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Base model name (e.g., mistralai/Mistral-7B-v0.1)"
    )
    parser.add_argument(
        "--trained_model",
        type=str,
        default=None,
        help="Path to trained model (QLoRA adapter)"
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Single prompt for inference"
    )
    parser.add_argument(
        "--batch",
        type=str,
        default=None,
        help="JSON file with list of prompts for batch inference"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file for batch results (JSON)"
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Start interactive mode"
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=256,
        help="Maximum new tokens to generate (default: 256)"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Temperature for sampling (default: 0.7)"
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.9,
        help="Top-p sampling (default: 0.9)"
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=50,
        help="Top-k sampling (default: 50)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Test setup without running inference"
    )

    args = parser.parse_args()

    try:
        # Initialize model loader
        model_loader = ModelLoader(
            base_model_name=args.model,
            trained_model_path=args.trained_model,
        )
        
        if not args.dry_run:
            model_loader.load()
        
        # Initialize inference engine
        inference = InferenceEngine(
            model_loader=model_loader,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
        )

        if args.dry_run:
            model_loader.log("Dry run - model loading skipped")
            model_loader.log("Setup looks good!")
            sys.exit(0)

        # Check CUDA
        if not torch.cuda.is_available():
            model_loader.log("CUDA not available! Inference requires GPU.", "ERROR")
            sys.exit(1)

        model_loader.log(f"CUDA available: {torch.cuda.is_available()}")

        # Handle different modes
        if args.interactive:
            inference.log("Starting interactive mode (type 'quit' to exit)")
            while True:
                try:
                    prompt = input("\n> ").strip()
                    if prompt.lower() in ['quit', 'exit', 'q']:
                        break
                    if prompt:
                        result = inference.generate(prompt)
                        print(f"\n{result}")
                except KeyboardInterrupt:
                    break
                except Exception as e:
                    inference.log(f"Error: {e}", "ERROR")

        elif args.batch:
            if not args.output:
                inference.log("Error: --output is required for batch mode", "ERROR")
                sys.exit(1)
            
            with open(args.batch, 'r', encoding='utf-8') as f:
                prompts = json.load(f)
            
            inference.log(f"Processing {len(prompts)} prompts")
            results = inference.batch_generate(prompts)
            
            output_data = [
                {"prompt": prompt, "response": result}
                for prompt, result in zip(prompts, results)
            ]
            
            with open(args.output, 'w', encoding='utf-8') as f:
                json.dump(output_data, f, indent=2)
            
            inference.log(f"Results saved to {args.output}")

        elif args.prompt:
            result = inference.generate(args.prompt)
            print(f"\n{result}")

        else:
            parser.print_help()
            sys.exit(1)

    except Exception as e:
        print(f"[ERROR] Inference failed: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
