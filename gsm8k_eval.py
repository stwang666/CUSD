import argparse
import json
import re
from pathlib import Path

TASK = "gsm8k_cot"
SHOTS = 8
PRIMARY = "boxed_aware"
MAX_NEW_TOKENS = 256

# Preserve the CUSD re-evaluation parser, including its historical diagnostics.
STRICT_ANSWER_RE = re.compile(r"The answer is (\-?[0-9\.\,]+)\.")
LMEVAL_FLEX_RE = re.compile(r"(-?[$0-9.,]{2,})|(-?[0-9]+)")
NUMBER_RE = re.compile(r"-?\$?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
ANSWER_PHRASE_RE = re.compile(
    r"(?:The answer is|answer is|answer:)\s*([^\n]*)",
    re.IGNORECASE,
)
UNTIL_STRINGS = ["Q:", "</s>", "<|im_end|>"]


def normalize_number(text):
    if text is None:
        return None
    text = str(text).strip()
    text = text.replace("$", "")
    text = text.replace(",", "")
    text = text.rstrip(".")
    text = text.strip()
    if text.endswith(".0"):
        text = text[:-2]
    return text


def extract_gold(answer_text):
    if answer_text is None:
        return None
    if "####" in answer_text:
        return normalize_number(answer_text.split("####")[-1])
    nums = NUMBER_RE.findall(str(answer_text))
    return normalize_number(nums[-1]) if nums else None


def extract_lmeval_strict(generation):
    if not generation:
        return None
    match = STRICT_ANSWER_RE.search(generation)
    return normalize_number(match.group(1)) if match else None


def extract_lmeval_flexible(generation):
    """Historical flexible-extract diagnostic with CUSD normalization."""
    if not generation:
        return None
    matches = LMEVAL_FLEX_RE.findall(generation)
    if not matches:
        return None
    match = matches[-1]
    if isinstance(match, tuple):
        nonempty = [m for m in match if m]
        if not nonempty:
            return None
        match = nonempty[0]
    return normalize_number(match)


def extract_boxed_aware(generation):
    """Prefer boxed final answers, then ####, answer phrases and the last number."""
    if not generation:
        return None

    boxed_matches = BOXED_RE.findall(generation)
    for boxed in reversed(boxed_matches):
        nums = NUMBER_RE.findall(boxed)
        if nums:
            return normalize_number(nums[-1])

    if "####" in generation:
        tail = generation.split("####")[-1]
        nums = NUMBER_RE.findall(tail)
        if nums:
            return normalize_number(nums[-1])

    answer_matches = ANSWER_PHRASE_RE.findall(generation)
    for answer_tail in reversed(answer_matches):
        nums = NUMBER_RE.findall(answer_tail)
        if nums:
            return normalize_number(nums[0])

    nums = NUMBER_RE.findall(generation)
    return normalize_number(nums[-1]) if nums else None


def is_correct(pred, gold):
    return pred is not None and gold is not None and normalize_number(pred) == normalize_number(gold)


def truncate_until(text):
    if not text:
        return text
    cut = len(text)
    for stop in UNTIL_STRINGS:
        idx = text.find(stop)
        if idx >= 0:
            cut = min(cut, idx)
    return text[:cut]


def load_gsm8k_cot_task():
    from lm_eval.tasks import TaskManager, get_task_dict

    task = get_task_dict([TASK], TaskManager())[TASK]
    return task[1] if isinstance(task, tuple) else task


def generate(model, tokenizer, prompts):
    import torch

    encoded = tokenizer(prompts, return_tensors="pt", padding=True)
    encoded = {k: v.to(model.device) for k, v in encoded.items()}
    width = encoded["input_ids"].shape[1]
    with torch.inference_mode():
        outputs = model.generate(
            **encoded, do_sample=False, num_beams=1, max_new_tokens=MAX_NEW_TOKENS,
            eos_token_id=model.generation_config.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    return [truncate_until(tokenizer.decode(row[width:], skip_special_tokens=True))
            for row in outputs]


EXTRACTORS = {
    "lmeval_strict": extract_lmeval_strict,
    "lmeval_flexible": extract_lmeval_flexible,
    PRIMARY: extract_boxed_aware,
}


def evaluate_gsm8k(model, tokenizer, *, batch_size=16, limit=None,
                   save_samples=False, seed=42):
    """Score one greedy completion per question with all three extractors."""
    task = load_gsm8k_cot_task()
    task.set_fewshot_seed(seed)
    docs = list(task.test_docs())[:limit]
    counts = dict.fromkeys(EXTRACTORS, 0)
    samples = []
    model.eval()
    old_padding = tokenizer.padding_side
    old_pad_token = tokenizer.pad_token
    try:
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        for start in range(0, len(docs), batch_size):
            batch = docs[start:start + batch_size]
            prompts = [task.fewshot_context(doc=doc, num_fewshot=SHOTS) for doc in batch]
            answers = generate(model, tokenizer, prompts)
            for i, (doc, text) in enumerate(zip(batch, answers, strict=True)):
                gold = extract_gold(doc.get("answer"))
                preds = {name: fn(text) for name, fn in EXTRACTORS.items()}
                for name, pred in preds.items():
                    counts[name] += is_correct(pred, gold)
                if save_samples:
                    samples.append(dict(index=start+i, prompt=prompts[i], generation=text,
                                        gold_answer=gold, predictions=preds))
            print(f"GSM8K [{start + len(batch)}/{len(docs)}] "
                  f"boxed-aware correct={counts[PRIMARY]}", flush=True)
    finally:
        tokenizer.padding_side = old_padding
        tokenizer.pad_token = old_pad_token

    return {
        "task": TASK, "protocol": "gsm8k_cot_lmeval_prompt_boxed_aware_v1",
        "prompt_mode": "plain", "num_fewshot": SHOTS, "num_samples": len(docs),
        "split": "test",
        "max_new_tokens": MAX_NEW_TOKENS, "do_sample": False, "until": UNTIL_STRINGS,
        "batch_size": batch_size, "seed": seed, "primary_metric": PRIMARY,
        "summary": {k: dict(correct=n, accuracy=n / len(docs) if docs else None)
                    for k, n in counts.items()},
        "samples": samples,
    }


def add_gsm8k_args(parser):
    parser.add_argument("--gsm8k-batch-size", type=int, default=16)
    parser.add_argument("--save-gsm8k-samples", action="store_true",
                        help="Include prompts, completions, targets and predictions in JSON")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True, help="HF model ID or local directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=42)
    add_gsm8k_args(parser)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, device_map="cpu",
    ).to("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    report = evaluate_gsm8k(
        model, tokenizer, batch_size=args.gsm8k_batch_size,
        limit=args.limit, save_samples=args.save_gsm8k_samples, seed=args.seed,
    )
    report["model_path"] = args.model_path
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(report["summary"])


if __name__ == "__main__":
    main()
