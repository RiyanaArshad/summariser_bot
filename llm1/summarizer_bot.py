import argparse
import json
import sys
import os
from typing import Dict, Any, List

from transformers import pipeline
from huggingface_hub import InferenceClient


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Text Summarizer Bot using various summarization models"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", type=str, help="Text to summarize as a string")
    group.add_argument(
        "--text-file", type=str, help="Path to a text file containing the content to summarize"
    )
    parser.add_argument("--max-length", type=int, default=150, help="Maximum length of summary")
    parser.add_argument("--min-length", type=int, default=30, help="Minimum length of summary")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--model", type=str, default="facebook/bart-large-cnn", 
                       help="Model to use for summarization")
    parser.add_argument("--json", action="store_true", help="Output JSON format")
    
    # API options
    parser.add_argument("--use-api", action="store_true", help="Use Hugging Face Inference API")
    parser.add_argument("--api-token", type=str, default=None, help="Hugging Face API token (or use HF_TOKEN env var)")

    return parser


def load_text(args: argparse.Namespace) -> str:
    if args.text is not None:
        return args.text
    try:
        with open(args.text_file, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as exc:
        print(f"Failed to read text file: {exc}", file=sys.stderr)
        sys.exit(2)


def select_device_arg(device_choice: str) -> int | str:
    if device_choice == "cpu":
        return -1
    if device_choice == "cuda":
        return 0
    return 0  # Default to CUDA if available, otherwise CPU


def create_pipeline(model_name: str, device_choice: str):
    return pipeline(
        task="summarization",
        model=model_name,
        tokenizer=model_name,
        device=select_device_arg(device_choice),
    )


def summarize_local(summarizer_pipe, text: str, max_length: int, min_length: int) -> Any:
    return summarizer_pipe(
        text,
        max_length=max_length,
        min_length=min_length,
        do_sample=False,
    )


def summarize_api(api_token: str | None, model_name: str, text: str, max_length: int, min_length: int) -> Dict[str, Any]:
    if api_token is None:
        api_token = os.getenv("HF_TOKEN")
    if not api_token:
        raise ValueError("No Hugging Face token provided. Use --api-token or set HF_TOKEN env variable.")
    client = InferenceClient(token=api_token)
    return client.summarization(
        text,
        model=model_name,
        parameters={"max_length": max_length, "min_length": min_length}
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    text = load_text(args)

    if args.use_api:
        result = summarize_api(args.api_token, args.model, text, args.max_length, args.min_length)
    else:
        summarizer_pipe = create_pipeline(args.model, args.device)
        result = summarize_local(summarizer_pipe, text, args.max_length, args.min_length)

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        if isinstance(result, list):
            summary = result[0].get("summary_text", "")
        else:
            summary = result.get("summary_text", "")
        print(summary)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
