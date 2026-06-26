import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from datasets import load_dataset, load_from_disk
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
# from hf_7B_model import GLAswaForCausalLM

# def load_test_data():
#     """Load a progressively larger test dataset for evaluation."""
#     test_data = [
#         "This is a test sequence.",
#         "Another test sequence follows.",
#         "This is a longer test sequence to evaluate the model's behavior.",
#         "Here is an even longer test sequence to further test the model's capabilities over extended inputs."
#     ]
#     return test_data
def load_test_dataset(name, disk_load=False, path=None):
    if disk_load:
        test = load_from_disk(path)
        return test if name == 'wikitext' else test['test']
    if name == 'wikitext':
        test = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    elif name == 'pg19':
        test = load_dataset("emozilla/pg19-test")
    test.save_to_disk(path)
    return test


def run_model(model, tokenizer, input_text, chunked_size=None):
    """Run the model with or without chunked prefill."""
    encodings = tokenizer(input_text, return_tensors="pt").to(model.device)
    input_ids = encodings.input_ids

    with torch.no_grad():
        if chunked_size:
            past_key_values = None
            outputs = []
            for begin_chunk in range(0, input_ids.size(1), chunked_size):
                end_chunk = min(begin_chunk + chunked_size, input_ids.size(1))
                chunk_input_ids = input_ids[:, begin_chunk:end_chunk]
                output = model(chunk_input_ids, use_cache=True, past_key_values=past_key_values)
                past_key_values = output.past_key_values
                outputs.append(output.logits)
            logits = torch.cat(outputs, dim=1)
        else:
            output = model(input_ids, use_cache=False)
            logits = output.logits

    return logits

def decode_logits(logits, tokenizer):
    """Decode logits to tokens using argmax."""
    token_ids = torch.argmax(logits, dim=-1)
    decoded_text = tokenizer.batch_decode(token_ids, skip_special_tokens=True)
    return decoded_text

def compare_outputs(model, tokenizer, input_text, chunked_size):
    """Compare outputs of chunked and non-chunked prefill."""
    print("Running without chunked prefill...")
    logits_no_chunk = run_model(model, tokenizer, input_text, chunked_size=None)

    print("Running with chunked prefill...")
    logits_chunked = run_model(model, tokenizer, input_text, chunked_size=chunked_size)

    # print("Logits without chunked prefill:")
    # print(logits_no_chunk)

    # print("Logits with chunked prefill:")
    # print(logits_chunked)

    decoded_no_chunk = decode_logits(logits_no_chunk, tokenizer)
    decoded_chunked = decode_logits(logits_chunked, tokenizer)

    print("Decoded tokens without chunked prefill:")
    print(decoded_no_chunk)

    print("Decoded tokens with chunked prefill:")
    print(decoded_chunked)

    diff = torch.abs(logits_no_chunk - logits_chunked).max()
    print(f"Max difference between outputs: {diff}")

if __name__ == "__main__":
    data_name='wikitext'
    # model_name = "V1-7B-sft-s2-chat"
    # model_name = "Qwen3-4B-Instruct-2507"
    device = "cuda:0"
    # MODEL_PATH = f"/mnt/jfzn/models/{model_name}"
    MODEL_PATH = f"/mnt/jfzn/pyq/ColossalAI-dev/checkpoints/sse_swa128_drop0p5_moba4k_top12_gdn_4b_lr5en6_bsz64_ep1_selective_1_aux1en3_pt69p86_ct512k5btk_sft500k/modeling"
    DATA_PATH = f'/mnt/jfzn/data/ppl_test/{data_name}'
    print("Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, use_fast=True, trust_remote_code=True)
    # model = GLAswaForCausalLM.from_pretrained(MODEL_PATH, trust_remote_code=True, torch_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, trust_remote_code=True, torch_dtype=torch.bfloat16)
    model.to(device)
    model.eval()


    # test = load_test_dataset(name=data_name, disk_load=True, path=DATA_PATH)
    # print("Data processing...")
    # encodings = tokenizer("\n\n".join(test["text"]), return_tensors="pt")

    test = load_test_dataset(name=data_name, disk_load=False, path=DATA_PATH)
    # encodings = tokenizer("\n\n".join(test["text"]), return_tensors="pt")
    test_data = '\n\n'.join(test['text'])

    # seqlens = [128, 512, 1024, 2048, 4096, 6144, 8192, 10240, 12800, 16384, 20480, 25600, 30720, 32768, 36864, 40960]
    seqlens = [128, 256, 512]
    for i, seqlen in enumerate(seqlens):
        sentence = test_data[:seqlen]
        print(f"\n--- Test {i + 1}: Input Length = {len(sentence.split())} words ---")
        input_text = sentence

        for chunked_size in [4, 8, 16, 32]:  # Gradually increasing chunk sizes
            print(f"\nTesting with chunk_size = {chunked_size}")
            compare_outputs(model, tokenizer, input_text, chunked_size)