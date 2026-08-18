# LLM Training Pipeline - Redshift Documentation

**Smart Susie's Zero-Nonsense LLM Training Setup**

---

## 🚀 Quick Start

```bash
# 1. Setup environment (uv required)
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt

# 2. Verify GPU
python3 -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"

# 3. Prepare data
python3 scripts/prepare_data.py

# 4. Train
python3 scripts/train.py


llm-project/
├── data/
│   ├── raw/               # Original files (DON'T TOUCH)
│   ├── processed/         # Cleaned/preprocessed data
│   └── versioned/         # Versioned datasets
├── models/
│   ├── checkpoints/       # Training checkpoints
│   └── outputs/           # Final models
├── scripts/
│   ├── prepare_data.py    # Data preprocessing
│   ├── train.py           # Training script
│   └── infer.py           # Inference script
├── logs/                  # Training logs
├── pyproject.toml         # Project config
├── requirements.txt       # Dependencies
└── README.md              # This file

🎯 Training Targets
Model Size	VRAM Required	Estimated Time	Use Case
7B	14GB	2-4 hours	Local testing
13B	24GB	4-8 hours	Better quality
70B	80GB+	1-2 days	Production

📊 Data Sources

Current datasets in susie-prod/:

    redshift_by_section.json - Structured Redshift docs
    redshift_corpus_full.md - Markdown format
    redshift_corpus_full.txt - Raw text
    redshift_pages.jsonl - JSON Lines format
 and more

Data prep command:
python3 scripts/prepare_data.py --input susie-prod/ --output data/raw/

🔥 Training Configurations
QLoRA (Recommended for 30GB VRAM)

python3 scripts/train.py \
    --model mistralai/Mistral-7B-v0.1 \
    --method qlora \
    --batch_size 4 \
    --epochs 3

Full Finetuning (7B only)

python3 scripts/train.py \
    --model mistralai/Mistral-7B-v0.1 \
    --method full \
    --batch_size 2 \
    --epochs 5

🛠️ Development

# Install dev dependencies
uv pip install -r requirements.txt -r requirements-dev.txt

# Format code
uv run ruff check .
uv run black .

# Run tests
uv run pytest

⚠️ Susie's Non-Negotiable Rules

    HANDLE EVERY ERROR - No bare except: clauses
    DRY RUN OR DIE - Always test with --dry-run first
    VERSION EVERYTHING - Models go in models/checkpoints/v1/
    ENVIRONMENT MANAGED - Always use the uv venv
    DESCRIPTIVE ERRORS - "Training failed at epoch 3, batch 42" NOT "Error"
    NO MAGIC DEPENDENCIES - Every package in requirements.txt
    EVIDENCE REQUIRED - Logs in logs/ or it didn't happen

📞 Support

When asking for help:

    Run the command
    Paste the EXACT error
    Show your system specs (nvidia-smi)
    Show what you've tried
