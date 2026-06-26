import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from datasets import load_dataset, load_from_disk
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig, AutoModel
# from hf_7B_model import GLAswaForCausalLM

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

def calc_sub_nlls(logits: torch.Tensor, labels: torch.Tensor, cumsum_loss: torch.Tensor, offset: int) -> list[tuple[int, torch.Tensor]]:
    """
    chunked prefill 过程中计算一个子区间内每一个点的 cumulative neg loglikelihood (loss),
    即从序列开始到当前位置 loss 的均值

    Args:

        logits: 这一段区间的 logits, shape 为 (batch_size, seqlen, vocab_size) ，可以假定 batch_size 为 1
        labels: 这一个序列的对应的 labels, 计算的时候应该向左偏移 1 
        cumsum_loss: 这一段区间之前的 cumsumloss
        offset: 当前区间起始的位置偏移
    Returns:
        out: 一个列表, 每个列表元素是一个元组，元组包含当前位置以及当前位置的 nll 均值
    """
    batch_size, seqlen, vocab_size = logits.shape
    assert batch_size == 1, "Batch size must be 1"

    # Shift logits and labels for calculation
    shifted_logits = logits[:, :-1, :].contiguous()
    shifted_labels = labels[:, 1:].contiguous()

    # Calculate log probabilities
    log_probs = torch.nn.functional.log_softmax(shifted_logits, dim=-1)

    # Gather the log probabilities corresponding to the labels
    label_log_probs = log_probs.gather(2, shifted_labels.unsqueeze(-1)).squeeze(-1)

    # Calculate negative log likelihood for each token
    token_nll = -label_log_probs

    # Cumulative sum of losses
    cumulative_losses = torch.cumsum(token_nll, dim=1) + cumsum_loss

    # Calculate mean loss up to each position
    mean_losses = cumulative_losses / torch.arange(offset + 1, seqlen + offset, device=logits.device).unsqueeze(0)

    # Prepare output as a list of tuples (position, mean_loss)
    out = [(offset + i + 1, mean_losses[0, i]) for i in range(seqlen - 1)]

    return out

def ppl_test(encodings, model, max_length, chunked_size = 2048):
    stride = max_length
    # stride = min(8192, max_length)
    seq_len = encodings.input_ids.size(1)
    print("Total sequence length: ", seq_len)

    nlls = []
    prev_end_loc = 0
    for begin_loc in range(0, seq_len, stride):
        if begin_loc >= stride :
            break # only calculate first 'stride' tokens
        end_loc = min(begin_loc + max_length, seq_len)
        trg_len = end_loc - prev_end_loc  # may be different from stride on last loop
        input_ids = encodings.input_ids[:, begin_loc:end_loc].to(device)
        target_ids = input_ids.clone()
        target_ids[:, :-trg_len] = -100

        with torch.no_grad():
            past_key_values = None
            chunk_cumsum_loss = 0
            # if begin_loc == stride :
            #     breakpoint()
            for begin_chunk in tqdm(range(0, trg_len, chunked_size)) :
                end_chunk = min(begin_chunk + chunked_size, trg_len)
                chunk_input_ids = input_ids[:, begin_chunk:end_chunk]
                chunk_target_ids = target_ids[:, begin_chunk:end_chunk]
                outputs = model(chunk_input_ids, 
                                labels=chunk_target_ids,
                                past_key_values = past_key_values,
                                use_cache=True)
                # if (past_key_values is not None and begin_chunk != begin_loc) :
                #     print(type(past_key_values), f'begin_chunk={begin_chunk}')
                past_key_values = outputs.past_key_values

                # loss is calculated using CrossEntropyLoss which averages over valid labels
                # N.B. the model only calculates loss over trg_len - 1 labels, because it internally shifts the labels
                # to the left by 1.
                # neg_log_likelihood = outputs.loss
                if end_chunk <= 1024 * 10 :
                    part_nlls = calc_sub_nlls(outputs.logits, chunk_target_ids, chunk_cumsum_loss, begin_chunk)
                    # loss = outputs.loss - model.aux_loss_coef * outputs.aux_loss
                    chunk_cumsum_loss += outputs.loss * (end_chunk - begin_chunk)
                    nlls.extend(part_nlls)
                else :

                    # loss = outputs.loss - model.aux_loss_coef * outputs.aux_loss
                    chunk_cumsum_loss += outputs.loss * (end_chunk - begin_chunk)
                    neg_log_likelihood = chunk_cumsum_loss / (end_chunk)
                    nlls.append((end_chunk, neg_log_likelihood))
        prev_end_loc = end_loc
        if end_loc == seq_len:
            break

    # ppl = float(torch.exp(torch.stack(nlls).mean()).detach().cpu())
    ppl = float(torch.exp(nlls[-1][1]).detach().cpu()) 
    print(f'PPL at length {max_length}: {ppl}')
    return nlls


if __name__ == '__main__':
    # model_name = "V1-7B-base"
    model_name = "Qwen2.5-7B-Instruct"
    # model_name = "spb2-4b-instruct"
    data_name = 'pg19'
    device = "cuda"
    MODEL_PATH = f"/mnt/jfzn/models/{model_name}"
    # MODEL_PATH = "/mnt/jfzn/fyp/spb2-4b-sft"
    DATA_PATH = f"/mnt/jfzn/data/ppl_test/{data_name}"
    RESULT_PATH=f"/mnt/jfzn/fyp/SpikingBrain-7B/res"
    print("Load model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, use_fast=True, trust_remote_code=True)
    # model = GLAswaForCausalLM.from_pretrained(MODEL_PATH, trust_remote_code=True, torch_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, trust_remote_code=True, torch_dtype=torch.bfloat16)
    model.to(device)
    model.eval()

    test = load_test_dataset(name=data_name, disk_load=True, path=DATA_PATH)
    print("Data processing...")
    # encodings = tokenizer("\n\n".join(test["text"]), return_tensors="pt")
    # breakpoint()
    encodings = tokenizer("\n\n".join([item["text"] for item in test]), return_tensors="pt")

    print(f"----------Model name: {model_name}----------")
    print("Start PPL testing...")
    # seqlens = [8192, 256_000, 1024_000]
    seqlens = [400_000]
    # seqlens = [8192]
    for seqlen in seqlens :  # note! only prefill the last seqlen
        nlls : list[tuple[int, torch.Tensor]] = ppl_test(encodings, model, seqlen, chunked_size = 1024)
        with open(os.path.join(RESULT_PATH, f"{model_name}_{data_name}_ppl_chunked_prefill_seqlen{seqlen}.txt"), "w") as f:
            for length, nll in nlls :
                f.write(f"{length},{nll.item()}\n") 

    print("End testing")

