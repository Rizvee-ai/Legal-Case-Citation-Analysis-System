from pathlib import Path
import json

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig


MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
DTYPE = torch.float32
DEVICE = "cpu"

DEFAULT_GEN_CONFIG = {
    "max_new_tokens": 512,
    "do_sample": False,
    "repetition_penalty": 1.08,
    "num_beams": 1
}


tokenizer = None
model = None


def load_llm():
    global tokenizer
    global model

    print("Loading tokenizer:")
    print(MODEL_ID)

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        use_fast=True
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Loading model:")
    print(MODEL_ID)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=DTYPE,
        low_cpu_mem_usage=True
    )

    model.to(DEVICE)
    model.eval()

    print("LLM loaded successfully.")


def get_llm():
    if tokenizer is None or model is None:
        load_llm()

    return model, tokenizer


def generate_llm_response(system_prompt, user_prompt, gen_config=None):
    current_model, current_tokenizer = get_llm()

    messages = [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": user_prompt
        }
    ]

    encoded = current_tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt"
    )

    if hasattr(encoded, "keys"):
        input_ids = encoded["input_ids"]
        attention_mask = encoded.get("attention_mask", torch.ones_like(input_ids))
    else:
        input_ids = encoded
        attention_mask = torch.ones_like(input_ids)

    input_ids = input_ids.to(DEVICE)
    attention_mask = attention_mask.to(DEVICE)

    effective_config = DEFAULT_GEN_CONFIG.copy()

    if gen_config is not None:
        effective_config.update(gen_config)

    generation_config = GenerationConfig.from_model_config(current_model.config)
    generation_config.pad_token_id = current_tokenizer.pad_token_id
    generation_config.eos_token_id = current_tokenizer.eos_token_id

    for key, value in effective_config.items():
        setattr(generation_config, key, value)

    if not generation_config.do_sample:
        generation_config.temperature = 1.0
        generation_config.top_p = 1.0
        generation_config.top_k = 50

    with torch.inference_mode():
        output_ids = current_model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            generation_config=generation_config
        )

    generated_ids = output_ids[0][input_ids.shape[-1]:]
    response = current_tokenizer.decode(
        generated_ids,
        skip_special_tokens=True
    )

    return response.strip()


def test_llm_generation():
    system_prompt = """
You are a legal NLP assistant.
You analyse legal case citation text.
Return concise English output only.
""".strip()

    user_prompt = """
Analyze the following legal case text.

Case text:
The court referred to Australian Broadcasting Tribunal v Bond [1990] HCA 33.
The earlier principle was applied when considering whether the decision maker had made a legal error.
The court followed the reasoning in the previous authority and dismissed the appeal.

Return JSON with these keys:
case_summary
citation_relationship
reasoning
limitation
""".strip()

    response = generate_llm_response(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        gen_config={
            "max_new_tokens": 384,
            "do_sample": False,
            "repetition_penalty": 1.08,
            "num_beams": 1
        }
    )

    print("\nLLM response:")
    print(response)


if __name__ == "__main__":
    test_llm_generation()