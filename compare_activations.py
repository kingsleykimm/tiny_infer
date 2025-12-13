#!/usr/bin/env python3
import time
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import numpy as np
import tqdm
model = AutoModelForCausalLM.from_pretrained(
    "/u/bjb3az/qwen2.c/models/Qwen2.5-1.5B-Instruct",
    torch_dtype=torch.bfloat16,
    device_map="cuda"
)
model = torch.compile(model)
tokenizer = AutoTokenizer.from_pretrained("/u/bjb3az/qwen2.c/models/Qwen2.5-1.5B-Instruct")

messages = [{"role": "user", "content": "Write an educational piece suited for college students related to the following text snippet: # What is the method used in statistical classification when dealing with multi-dimensional discrete target labels? If the training set is a set of $n$-tuples, with discrete labels, one can standardly use multinomial logistic regression (softmax), but what if the target labels are pairs of discrete values, or more generally, an $m$-tuple of discrete values? Is there any method I can use, or am I allowed to perform $m$ separate softmax regression classifications, for eDo not include a title or an introduction, simply write the content without headlines and introductory phrases. Do not use images."}]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors="pt").to("cuda")

print("Input token IDs:", inputs['input_ids'][0].tolist()[:20])
print("Input shape:", inputs['input_ids'].shape)

# Get embeddings
times = []
for i in tqdm.tqdm(range(25)):
        torch.cuda.synchronize()
        start_time = time.time()
        outputs = model.generate(inputs['input_ids'], use_cache=True, max_new_tokens=10000)
        torch.cuda.synchronize()
        end_time = time.time()  

        generated_tokens = outputs.shape[1] - inputs['input_ids'].shape[1]
        times.append(generated_tokens / (end_time - start_time))
print("Tokens per second:", sum(times) / len(times))

# Qwen 2.5-1.5B-Instruct TPS with KV cache:88.49038470696101, without KV cache:  79.78056337084317

print(tokenizer.decode(outputs[0]))
"""
RMS Norm : Hf
values=tensor([25.6250,  4.5000,  4.4375,  2.0781,  1.9141,  1.8750,  1.8125,  1.5625,
         1.5547,  1.5156,  1.2031,  1.1797,  1.1719,  1.1641,  1.1484,  1.1172,
         1.1016,  1.0781,  1.0625,  1.0469], device='cuda:0',
       dtype=torch.bfloat16),
indices=tensor([ 609,  553, 1424,  354, 1360,  518, 1161, 1068,  530,  403,  633,  574,
          28, 1076, 1262,  722,  589,  335,  969,  802], device='cuda:0'))

c++:
token[0]: 609, logit[0]: 25.712124
token[1]: 553, logit[1]: 4.499868
token[2]: 1424, logit[2]: 4.455290
token[3]: 354, logit[3]: 2.070946
token[4]: 1360, logit[4]: 1.906244
token[5]: 518, logit[5]: 1.870532
token[6]: 1161, logit[6]: 1.805759
token[7]: 1068, logit[7]: 1.565447
token[8]: 530, logit[8]: 1.556550
token[9]: 403, logit[9]: 1.515636
token[10]: 633, logit[10]: 1.201315
token[11]: 574, logit[11]: 1.179827
token[12]: 28, logit[12]: 1.171823
token[13]: 1076, logit[13]: 1.161848
token[14]: 1262, logit[14]: 1.147810
token[15]: 722, logit[15]: 1.119179
token[16]: 589, logit[16]: 1.100708
token[17]: 335, logit[17]: 1.072108
token[18]: 969, logit[18]: 1.062103
token[19]: 802, logit[19]: 1.044801

QKV projections:
values=tensor([65.5000, 55.7500, 55.5000, 55.0000, 53.5000, 52.5000, 51.2500, 50.7500,
        50.0000, 49.7500, 49.5000, 48.5000, 44.5000, 44.0000, 44.0000, 42.5000,
        40.7500, 38.0000, 36.5000, 36.0000], device='cuda:0',
       dtype=torch.bfloat16),
indices=tensor([254, 255, 185, 248, 384, 187, 511, 504, 442, 510, 251, 441, 507, 186,
        236, 189, 445, 443, 492, 388], device='cuda:0'))

token[0]: 254, logit[0]: 65.500000
token[1]: 255, logit[1]: 56.000000
token[2]: 185, logit[2]: 55.750000
token[3]: 248, logit[3]: 55.250000
token[4]: 384, logit[4]: 53.500000
token[5]: 187, logit[5]: 52.500000
token[6]: 511, logit[6]: 51.250000
token[7]: 504, logit[7]: 50.750000
token[8]: 442, logit[8]: 50.000000
token[9]: 510, logit[9]: 49.750000
token[10]: 251, logit[10]: 49.500000
token[11]: 441, logit[11]: 48.500000
token[12]: 507, logit[12]: 44.500000
token[13]: 186, logit[13]: 44.250000
token[14]: 236, logit[14]: 44.250000
token[15]: 189, logit[15]: 42.750000
token[16]: 445, logit[16]: 40.750000
token[17]: 443, logit[17]: 38.000000
token[18]: 492, logit[18]: 36.500000
token[19]: 388, logit[19]: 36.000000

Q Rope (Huggingface)
values=tensor([65.5000, 55.7500, 55.5000, 55.0000, 52.5000, 51.2500, 50.7500, 50.0000,
        49.7500, 49.5000, 48.5000, 44.5000, 44.0000, 44.0000, 42.5000, 40.7500,
        40.7500, 38.0000, 36.5000, 32.7500], device='cuda:0',
       dtype=torch.bfloat16),
indices=tensor([254, 255, 185, 248, 187, 511, 504, 442, 510, 251, 441, 507, 186, 236,
        189, 384, 445, 443, 492, 450], device='cuda:0'))


C++ Rope outputs (Query ):
token[0]: 254, logit[0]: 65.500000
token[1]: 384, logit[1]: 62.500000
token[2]: 185, logit[2]: 60.000000
token[3]: 187, logit[3]: 58.750000
token[4]: 255, logit[4]: 56.000000
token[5]: 248, logit[5]: 55.250000
token[6]: 511, logit[6]: 51.250000
token[7]: 441, logit[7]: 51.250000
token[8]: 504, logit[8]: 50.750000
token[9]: 510, logit[9]: 49.750000
token[10]: 251, logit[10]: 49.500000
token[11]: 443, logit[11]: 45.250000
token[12]: 507, logit[12]: 44.500000
token[13]: 236, logit[13]: 44.250000
token[14]: 442, logit[14]: 43.500000
token[15]: 389, logit[15]: 37.750000
token[16]: 189, logit[16]: 37.250000
token[17]: 445, logit[17]: 37.000000
token[18]: 492, logit[18]: 36.500000
token[19]: 186, logit[19]: 35.500000

attention output:
values=tensor([4.9062, 3.8906, 1.6094, 1.5000, 1.4922, 1.0469, 1.0156, 0.9961, 0.9297,
        0.7539, 0.6719, 0.6562, 0.6406, 0.6250, 0.5664, 0.5625, 0.5391, 0.4883,
        0.4883, 0.4805], device='cuda:0', dtype=torch.bfloat16),
indices=tensor([ 713,  609,  553,  147, 1401,  827, 1215, 1124,  940,  286, 1301, 1157,
        1229,  588, 1475, 1214, 1400,  742,  316,  632], device='cuda:0'))

token[0]: 713, logit[0]: 4.892504
token[1]: 609, logit[1]: 4.101815
token[2]: 553, logit[2]: 1.824626
token[3]: 1401, logit[3]: 1.425707
token[4]: 147, logit[4]: 1.421076
token[5]: 1124, logit[5]: 1.131251
token[6]: 940, logit[6]: 1.071221
token[7]: 827, logit[7]: 1.053173
token[8]: 1215, logit[8]: 0.990374
token[9]: 286, logit[9]: 0.937725
token[10]: 1301, logit[10]: 0.675388
token[11]: 1157, logit[11]: 0.673046
token[12]: 588, logit[12]: 0.670021
token[13]: 1229, logit[13]: 0.613640
token[14]: 1475, logit[14]: 0.584376
token[15]: 1165, logit[15]: 0.572796
token[16]: 1400, logit[16]: 0.542609
token[17]: 773, logit[17]: 0.537733
token[18]: 368, logit[18]: 0.511492
token[19]: 1529, logit[19]: 0.490495

After first decoder layer:

values=tensor([5.9375, 5.0625, 1.5781, 1.5391, 1.4062, 1.2266, 1.1875, 1.0234, 0.9609,
        0.8867, 0.8203, 0.8125, 0.7422, 0.7305, 0.7266, 0.7148, 0.6719, 0.6445,
        0.6406, 0.6016], device='cuda:0', dtype=torch.bfloat16),
indices=tensor([ 713,  609,  553, 1401,  147,  827, 1215, 1301,  940, 1124,  286,  632,
        1475,  588, 1400, 1214, 1161, 1499,  742,  316], device='cuda:0'))
"""