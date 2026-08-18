#!/usr/bin/env python3
"""
Data Preparation Script for LLM Training Pipeline
Processes raw Redshift documentation into training-ready datasets.
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from tqdm import tqdm


class DataPreparer:
    """Handles data preprocessing for LLM training."""

    def __init__(self, input_dir: str, output_dir: str, dry_run: bool = False):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.dry_run = dry_run

        # Ensure output directories exist
        if not dry_run:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            (self.output_dir / "raw").mkdir(parents=True, exist_ok=True)
            (self.output_dir / "processed").mkdir(parents=True, exist_ok=True)
            (self.output_dir / "versioned").mkdir(parents=True, exist_ok=True)

    def log(self, message: str, level: str = "INFO") -> None:
        """Log messages with level prefix."""
        print(f"[{level}] {message}")

    def read_input_files(self) -> Dict[str, Path]:
        """Find and return all input files in the input directory."""
        # Only process known data file extensions
        valid_extensions = {'.jsonl', '.json', '.txt', '.md'}
        
        input_files = {}
        for f in self.input_dir.glob("*"):
            if f.is_file():
                # Skip hidden files, HTML, and config files
                if f.name.startswith('.') or f.suffix.lower() == '.html':
                    continue
                # Only include data files
                if f.suffix.lower() in valid_extensions:
                    input_files[f.name] = f
        return input_files

    def clean_text(self, text: str) -> str:
        """Clean and normalize text for training."""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        # Remove special characters that aren't useful
        text = re.sub(r'[\x00-\x1f\x7f-\x9f]', '', text)
        return text.strip()

    def process_jsonl(self, input_path: Path, output_path: Path) -> int:
        """Process JSONL files into cleaned text."""
        processed_count = 0
        with open(input_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        processed_data = []
        for line in tqdm(lines, desc=f"Processing {input_path.name}"):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                if 'text' in record:
                    cleaned = self.clean_text(record['text'])
                    if cleaned:
                        processed_data.append({'text': cleaned})
                        processed_count += 1
                elif 'content' in record:
                    cleaned = self.clean_text(record['content'])
                    if cleaned:
                        processed_data.append({'text': cleaned})
                        processed_count += 1
            except json.JSONDecodeError:
                # Skip lines that aren't valid JSON (e.g., HTML files)
                continue

        if not self.dry_run:
            with open(output_path, 'w', encoding='utf-8') as f:
                for item in processed_data:
                    f.write(json.dumps(item) + '\n')

        return processed_count

    def process_txt(self, input_path: Path, output_path: Path) -> int:
        """Process TXT files into cleaned text."""
        with open(input_path, 'r', encoding='utf-8') as f:
            text = f.read()

        cleaned = self.clean_text(text)
        
        if not self.dry_run:
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(cleaned)

        return 1 if cleaned else 0

    def process_markdown(self, input_path: Path, output_path: Path) -> int:
        """Process Markdown files into cleaned text."""
        with open(input_path, 'r', encoding='utf-8') as f:
            text = f.read()

        # Remove markdown formatting
        cleaned = re.sub(r'#+\s*', '', text)  # Headers
        cleaned = re.sub(r'\*\*([^*]+)\*\*', r'\1', cleaned)  # Bold
        cleaned = re.sub(r'\*([^*]+)\*', r'\1', cleaned)  # Italic
        cleaned = re.sub(r'`([^`]+)`', r'\1', cleaned)  # Code
        cleaned = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', cleaned)  # Links
        cleaned = re.sub(r'!\[[^\]]+\]\([^)]+\)', '', cleaned)  # Images
        cleaned = re.sub(r'\n{3,}', '\n\n', cleaned)  # Multiple newlines
        cleaned = self.clean_text(cleaned)

        if not self.dry_run:
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(cleaned)

        return 1 if cleaned else 0

    def process_json(self, input_path: Path, output_path: Path) -> int:
        """Process JSON files into cleaned text."""
        with open(input_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        processed_data = []
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    for key, value in item.items():
                        if isinstance(value, str):
                            cleaned = self.clean_text(value)
                            if cleaned:
                                processed_data.append({'text': cleaned})
        elif isinstance(data, dict):
            for key, value in data.items():
                if isinstance(value, str):
                    cleaned = self.clean_text(value)
                    if cleaned:
                        processed_data.append({'text': cleaned})

        if not self.dry_run:
            with open(output_path, 'w', encoding='utf-8') as f:
                for item in processed_data:
                    f.write(json.dumps(item) + '\n')

        return len(processed_data)

    def process_file(self, input_path: Path) -> Optional[Path]:
        """Process a single file based on its extension."""
        suffix = input_path.suffix.lower()
        
        if suffix == '.jsonl':
            output_path = self.output_dir / "processed" / f"{input_path.stem}_processed.jsonl"
            count = self.process_jsonl(input_path, output_path)
        elif suffix == '.txt':
            output_path = self.output_dir / "processed" / f"{input_path.stem}_processed.txt"
            count = self.process_txt(input_path, output_path)
        elif suffix == '.md':
            output_path = self.output_dir / "processed" / f"{input_path.stem}_processed.txt"
            count = self.process_markdown(input_path, output_path)
        elif suffix == '.json':
            output_path = self.output_dir / "processed" / f"{input_path.stem}_processed.jsonl"
            count = self.process_json(input_path, output_path)
        else:
            self.log(f"Skipping unsupported file: {input_path.name}", "WARNING")
            return None

        self.log(f"Processed {input_path.name} -> {output_path.name} ({count} items)")
        return output_path

    def copy_to_raw(self, input_path: Path) -> Path:
        """Copy input file to raw directory."""
        output_path = self.output_dir / "raw" / input_path.name
        
        # Check if input is already in the raw directory
        try:
            if input_path.resolve() != output_path.resolve():
                if not self.dry_run:
                    import shutil
                    shutil.copy2(input_path, output_path)
                self.log(f"Copied {input_path.name} -> raw/{input_path.name}")
            else:
                self.log(f"Skipped copying {input_path.name} (already in raw/)")
        except Exception:
            # If paths can't be resolved, try copying anyway
            if not self.dry_run:
                import shutil
                shutil.copy2(input_path, output_path)
            self.log(f"Copied {input_path.name} -> raw/{input_path.name}")
        
        return output_path

    def run(self) -> int:
        """Run the data preparation pipeline."""
        self.log("Starting data preparation pipeline")
        self.log(f"Input directory: {self.input_dir}")
        self.log(f"Output directory: {self.output_dir}")
        self.log(f"Dry run: {self.dry_run}")

        input_files = self.read_input_files()
        self.log(f"Found {len(input_files)} input files")

        total_processed = 0
        for filename, input_path in input_files.items():
            try:
                self.log(f"\nProcessing: {filename}")
                
                # Copy to raw
                self.copy_to_raw(input_path)
                
                # Process file
                output_path = self.process_file(input_path)
                if output_path:
                    total_processed += 1
                    
            except Exception as e:
                self.log(f"Error processing {filename}: {e}", "ERROR")
                if not self.dry_run:
                    raise

        self.log(f"\nData preparation complete!")
        self.log(f"Total files processed: {total_processed}")
        return total_processed


def main():
    parser = argparse.ArgumentParser(
        description="Prepare data for LLM training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python prepare_data.py --input susie-prod/ --output data/
  python prepare_data.py --input susie-prod/ --output data/ --dry-run
        """
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input directory containing raw data files"
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output directory for processed data"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run without writing any files"
    )

    args = parser.parse_args()

    try:
        preparer = DataPreparer(
            input_dir=args.input,
            output_dir=args.output,
            dry_run=args.dry_run
        )
        result = preparer.run()
        sys.exit(0 if result > 0 else 1)
    except Exception as e:
        print(f"[ERROR] Data preparation failed: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
