"""One-time offline cache download for Qwen/Qwen2.5-1.5B (1.54B modern LLM) -> data_cache/qwen25_15b."""
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def main() -> None:
    qdir = Path("data_cache/qwen25_15b")
    if (qdir / "config.json").exists():
        print("Qwen2.5-1.5B already cached at", qdir)
        return
    print("Downloading Qwen/Qwen2.5-1.5B (BF16)...")
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B")
    mod = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B", dtype=torch.bfloat16)
    qdir.mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(str(qdir))
    mod.save_pretrained(str(qdir))
    print("Saved Qwen2.5-1.5B to", qdir)

if __name__ == "__main__":
    main()
