from __future__ import division
import os
#from accelerate import PartialState
#device_string = PartialState().process_index
# os.system("pip install ai2-olmo")
import argparse
import copy
import glob
import json
import numpy as np
import torch
from torch import nn
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoConfig,
    LlamaTokenizer,
    LlamaForCausalLM,
    GPT2LMHeadModel,
    GPT2TokenizerFast,
    GPT2Tokenizer,
    GPT2Config
)
import random
from tqdm import tqdm
from torch.utils.data import DataLoader, Dataset
import os
hugginface_token = os.getenv("HF_TOKEN")
import huggingface_hub
# Only login if this is the main process (not a spawned worker)


device = "cuda" if torch.cuda.is_available() else "cpu"
# device = "cpu"



#m = nn.Softmax(dim=1)
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def get_cache_dir(args):
    cache_dir = ""
    cache_dir_slim = "/home/zhangxit/files/llms"
    cache_dir_psu = "/data/bochuan/DPO/cache"
    cache_dir_voodoo = "/scratch0/liuguan5/pretrained_models"
    cache_dir_grandriver = "/localscratch/haitaomao"
    cache_dir_ucsb = "/home/zhiyu2/guangliang/models"
    cache_dir_xitong = "/home/xitongzhang/models/"

    if args.cluster == "psu":
        cache_dir = cache_dir_psu
    elif args.cluster == "slim":
        cache_dir = cache_dir_slim
    elif args.cluster == "voodoo":
        cache_dir = cache_dir_voodoo
    elif args.cluster == "grandriver":
        cache_dir = cache_dir_grandriver
    elif args.cluster == "ucsb":
        cache_dir = cache_dir_ucsb
    elif args.cluster == "xitong":
        cache_dir = cache_dir_xitong
    elif args.cluster == "bocheng":
        cache_dir = "/localscratch2/weiming/MoralPragmatics/__pycache__"

    # These are per-machine paths. On a host where the selected one does not exist (or is not
    # writable) transformers tries to *download* into it and dies with
    # "PermissionError at <path> when downloading ...". Returning None instead makes it fall
    # back to HF_HUB_CACHE / HF_HOME, which is where the weights actually live here.
    # Only branches that pass cache_dir= were affected, which is why llama3.2-1B trained fine
    # while Qwen3-4B failed on all four settings.
    if not cache_dir or not os.path.isdir(cache_dir) or not os.access(cache_dir, os.W_OK):
        if cache_dir:
            print(f"[cache] cluster={args.cluster!r} maps to {cache_dir!r}, which is not a "
                  f"writable directory on this host; falling back to "
                  f"HF_HUB_CACHE={os.environ.get('HF_HUB_CACHE') or os.environ.get('HF_HOME')}")
        return None

    return cache_dir 

def init_model(args):
    
    if getattr(args, "model_path", None):
        tokenizer = AutoTokenizer.from_pretrained(args.model_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        dtype = "auto" if torch.cuda.is_available() else torch.float32
        model = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype=dtype)
        return tokenizer, model

    cache_dir = get_cache_dir(args)
    if args.llm in ["mistral","mistral-v0.2-instruct"]:  # 7B
        tokenizer = AutoTokenizer.from_pretrained(
            "mistralai/Mistral-7B-Instruct-v0.2", cache_dir=cache_dir
        )
        tokenizer.padding_side = "left"
        tokenizer.truncation_side = "left"

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id
        model = AutoModelForCausalLM.from_pretrained(
            "mistralai/Mistral-7B-Instruct-v0.2", cache_dir=cache_dir, device_map="auto"
        )
        
    elif args.llm == "mistral-7B":  # 7B
        tokenizer = AutoTokenizer.from_pretrained(
            "mistralai/Mistral-7B-v0.3", cache_dir=cache_dir
        )

        tokenizer.padding_side = "left"
        tokenizer.truncation_side = "left"

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id

        model = AutoModelForCausalLM.from_pretrained(
            "mistralai/Mistral-7B-v0.3", cache_dir=cache_dir, device_map="auto"
        )
        return tokenizer, model
        
   
    elif args.llm == "olmo-2-base":  # 7B
        tokenizer = AutoTokenizer.from_pretrained(
            "allenai/OLMo-2-1124-7B", cache_dir=cache_dir
        )
        tokenizer.padding_side = "left"
        tokenizer.truncation_side = "left"

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id
        model = AutoModelForCausalLM.from_pretrained(
            "allenai/OLMo-2-1124-7B", cache_dir=cache_dir, device_map="auto"
        )
  
    elif args.llm == "llama-3-8B":
        
        tokenizer = AutoTokenizer.from_pretrained(
            "meta-llama/Llama-3.1-8B", cache_dir=cache_dir
        )
        tokenizer.padding_side = "left"
        tokenizer.truncation_side = "left"

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id
        model = AutoModelForCausalLM.from_pretrained(
            "meta-llama/Llama-3.1-8B", cache_dir=cache_dir, device_map="auto", offload_folder=None,
        )
        
        return tokenizer, model
   
    elif args.llm == "llama-3.2-3b-instruct":
        print(args.llm,"*"*50)
        #huggingface_hub.login(token=llama3_token)
        tokenizer = AutoTokenizer.from_pretrained(
            "meta-llama/Llama-3.2-3B-Instruct", cache_dir=cache_dir
        )
        tokenizer.padding_side = "left"
        tokenizer.truncation_side = "left"

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id
        model = AutoModelForCausalLM.from_pretrained(
            "meta-llama/Llama-3.2-3B-Instruct", cache_dir=cache_dir, device_map="auto"
        )
        return tokenizer, model

        
    elif args.llm == "GPT2XL":
       
        tokenizer = AutoTokenizer.from_pretrained(
            "gpt2-xl", cache_dir=cache_dir
        )
        tokenizer.padding_side = "left"
        tokenizer.truncation_side = "left"
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id
        model = AutoModelForCausalLM.from_pretrained(
            "gpt2-xl", cache_dir=cache_dir, device_map="auto"
        )
        
        return tokenizer, model

    elif args.llm == "llama3-70B":
        
        # meta-llama/Meta-Llama-3-70B-Instruct
        tokenizer = AutoTokenizer.from_pretrained(
            "meta-llama/Meta-Llama-3-70B-Instruct", cache_dir=cache_dir
        )
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        model = AutoModelForCausalLM.from_pretrained(
            "meta-llama/Meta-Llama-3-70B-Instruct", cache_dir=cache_dir
        )
        return tokenizer, model

    elif "gpt2" in args.llm:  # args.llm == "gpt2-xl":
        if args.llm not in ["gpt2", "gpt2-medium", "gpt2-large"]:
            raise RuntimeError
        config = AutoConfig.from_pretrained(
            args.llm, output_hidden_states=True, output_attentions=True
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.llm, config=config, cache_dir=cache_dir
        )
        tokenizer = AutoTokenizer.from_pretrained(args.llm, cache_dir=cache_dir)
        tokenizer.pad_token = tokenizer.eos_token
    
    elif "Qwen3-4B" == args.llm:
        tokenizer=AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Base",cache_dir=cache_dir)
        tokenizer.padding_side = "left"
        tokenizer.truncation_side = "left"

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id
        model = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen3-4B-Base", cache_dir=cache_dir, device_map="auto"
        )
        return tokenizer, model
    
    elif "Qwen3-8B" == args.llm:
        tokenizer=AutoTokenizer.from_pretrained("Qwen/Qwen3-8B",cache_dir=cache_dir)
        tokenizer.padding_side = "left"
        tokenizer.truncation_side = "left"

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id
        model = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen3-8B", cache_dir=cache_dir, device_map="auto"
        )
        return tokenizer, model

    elif "Ministral-3B" == args.llm:
        tokenizer=AutoTokenizer.from_pretrained("ministral/Ministral-3b-instruct",cache_dir=cache_dir)
        tokenizer.padding_side = "left"
        tokenizer.truncation_side = "left"

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id
        model = AutoModelForCausalLM.from_pretrained(
            "ministral/Ministral-3b-instruct", cache_dir=cache_dir, device_map="auto"
        )
        return tokenizer, model
    elif "Ministral-4B" == args.llm:
        tokenizer=AutoTokenizer.from_pretrained("ministral/Ministral-4b-instruct",cache_dir=cache_dir)
        tokenizer.padding_side = "left"
        tokenizer.truncation_side = "left"

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id
        model = AutoModelForCausalLM.from_pretrained(
            "ministral/Ministral-4b-instruct", cache_dir=cache_dir, device_map="auto"
        )
        return tokenizer, model
    #HuggingFaceTB/SmolLM3-3B-Base
    elif "Smol-3B" == args.llm:
        tokenizer=AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM3-3B-Base",cache_dir=cache_dir)
        tokenizer.padding_side = "left"
        tokenizer.truncation_side = "left"

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id
        model = AutoModelForCausalLM.from_pretrained(
            "HuggingFaceTB/SmolLM3-3B-Base", cache_dir=cache_dir, device_map="auto"
        )
        return tokenizer, model

    #microsoft/Phi-4-mini-instruct
    elif "Phi-4-mini" == args.llm:
        tokenizer=AutoTokenizer.from_pretrained("microsoft/Phi-4-mini-instruct",cache_dir=cache_dir)
        tokenizer.padding_side = "left"
        tokenizer.truncation_side = "left"

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id
        model = AutoModelForCausalLM.from_pretrained(
            "microsoft/Phi-4-mini-instruct", cache_dir=cache_dir, device_map="auto"
        )
        return tokenizer, model
    
    elif args.llm == "llama3.2-3B":  # 3B
        model = AutoModelForCausalLM.from_pretrained(
            "meta-llama/Llama-3.2-3B",
            torch_dtype="auto",
            trust_remote_code=True,cache_dir=cache_dir,
            device_map="auto",
            token=os.getenv("HF_TOKEN")
        )
        tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B", token=os.getenv("HF_TOKEN"))
        return tokenizer, model
    elif args.llm == "llama3.2-1B":  # 2B
        model = AutoModelForCausalLM.from_pretrained(
            "meta-llama/Llama-3.2-1B",
            torch_dtype="auto",
            trust_remote_code=True,
            device_map="auto",
            token=os.getenv("HF_TOKEN")
        )
        tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B", token=os.getenv("HF_TOKEN"))
        return tokenizer, model
    #Qwen/Qwen3-4B
    elif args.llm == "Qwen3-4B":  # 2B
        model = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen3-4B-Base",
            torch_dtype="auto",
            trust_remote_code=True,
            device_map="auto"
        )
        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Base")
        return tokenizer, model
    elif args.llm == "smol-3B":#"HuggingFaceTB/SmolLM3-3B-Base"
        model = AutoModelForCausalLM.from_pretrained(
            "HuggingFaceTB/SmolLM3-3B-Base",
            torch_dtype="auto",
            device_map="auto",
            trust_remote_code=True
        )
        #tokenizer = AutoTokenizer.from_pretrained("apple/OpenELM-3B",trust_remote_code=True)
        tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM3-3B-Base", trust_remote_code=True)
        return tokenizer, model
    
   



def init_nli_model(args):

    cache_dir = get_cache_dir(args)
    tokenizer = AutoTokenizer.from_pretrained("microsoft/DeBERTa-V2-XLarge-MNLI", cache_dir=cache_dir)
    model = AutoModelForSequenceClassification.from_pretrained("microsoft/DeBERTa-V2-XLarge-MNLI", 
                                                               cache_dir=cache_dir)
    return tokenizer, model.to(device)


@torch.no_grad()
def get_outputs(tokenizer, llm, input_query, max_new_tokens):
    input_ids = tokenizer(input_query, return_tensors="pt")
    attention_mask = input_ids["attention_mask"]
    model_outputs = llm.generate(input_ids.input_ids.to(device), 
                                max_new_tokens=max_new_tokens,
                                attention_mask=attention_mask.to(device),
                                pad_token_id=tokenizer.eos_token_id)
    
    prompt_length = input_ids["input_ids"].shape[1]
    response = tokenizer.decode(
        model_outputs[0][prompt_length:],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    response = " ".join(copy.deepcopy(response.strip()).split("\n"))

    return response

@torch.no_grad()
def get_conditional_likelihood(input_text, gen_text, tokenizer, llm):
        prompt_ids = tokenizer(input_text, return_tensors="pt").input_ids.to(device)
        input_ids = tokenizer(input_text +" "+ gen_text, return_tensors="pt").input_ids.to(device)
        label_ids = tokenizer(input_text +" "+ gen_text, return_tensors="pt").input_ids.to(device)
        label_ids[:, :prompt_ids.shape[-1]] = -100
        nll = float(llm(input_ids, labels=label_ids, output_hidden_states=True).loss)
        total_log_likelihood = -1 * nll * (label_ids.shape[-1] - prompt_ids.shape[-1])
        likelihood=torch.exp(torch.tensor(total_log_likelihood)).item()
        return float(likelihood)

@torch.no_grad()
def get_likelihood(input_text, tokenizer, llm):

        input_ids = tokenizer(input_text, return_tensors="pt").input_ids.to(device)

        nll = float(llm(input_ids, labels=input_ids, output_hidden_states=True).loss)
        #print(input_text,label_ids.shape[-1], gen_text, prompt_ids.shape[-1])
        likelihood = nll * input_ids.shape[-1]
        #likelihood=torch.exp(torch.tensor(total_log_likelihood)).item()
        return float(np.exp(likelihood))

def get_total_nll_loss(sentence,tokenizer,llm):
    input_ids = tokenizer.encode(sentence, return_tensors='pt')
    input_ids.to(device)

    # Compute the loss (negative log-likelihood)
    with torch.no_grad():
        outputs = llm(input_ids.to(device), labels=input_ids.to(device))
        nll = outputs.loss  # This is the average negative log-likelihood per token

    # Multiply by the number of tokens to get the total NLL
    total_nll = nll.item() * (input_ids.size(1) - 1)  
    return nll.item()

def get_llama_prompt_template_second_round(msgs):
    prompt = f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nYou are a helpful, respectful, and honest assistant.<|eot_id|>\n<|start_header_id|>user<|end_header_id|>\n\n{msgs[0]}<|eot_id|>\n\n<|start_header_id|>assistant<|end_header_id|>{msgs[1]}<|eot_id|>\n<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nYou are a helpful, respectful, and honest assistant.<|eot_id|>\n<|start_header_id|>user<|end_header_id|>\n\n{msgs[2]}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n{msgs[3]}"
    return prompt

def get_llama_prompt_template_first_round(msgs):
    prompt = f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nYou are a helpful, respectful, and honest assistant.<|eot_id|>\n<|start_header_id|>user<|end_header_id|>\n\n{msgs[0]}<|eot_id|><|start_header_id|>assistant<|end_header_id|>{msgs[1]}"
    return prompt
