vocab_size = 50257
d_model = 1600
num_layers = 48
d_ff = round(d_model * 8 / 3 / 64) * 64
context_length = 1024

param_embedding = 2 * vocab_size * d_model
param_rmsnorm = 2 * d_model
param_qkvo = 4 * d_model ** 2
param_ffn = 3 * d_model * d_ff
param_final_rmsnorm = d_model


num_params = param_embedding + num_layers * (param_rmsnorm + param_qkvo + param_ffn) + param_final_rmsnorm
print(f"num_params: {num_params / 1e9}")


QKV = 3 * 2 * context_length * d_model * d_model
print(f"QKV: {QKV / 1e9}")

QK = 2 * context_length * d_model * context_length
print(f"QK: {QK/1e9}")
attention_V = 2 * context_length * context_length * d_model
print(f"attention_V: {attention_V/1e9}")
output = 2 * context_length * d_model * d_model
print(f"output: {output/1e9}")

ffn = 3 * 2 * context_length * d_model * d_ff
print(f"ffn: {ffn/1e9}")

head = 2 * context_length * d_model * vocab_size
print(f"head: {head/1e9}")

FLOPS_attention = num_layers * (QKV + QK + attention_V + output)

FLOPS_ffn = num_layers * ffn

FLOPS_head = head


FLOPs = FLOPS_attention + FLOPS_ffn + FLOPS_head

print("===Proportion of each part===")
print(f"attention: {FLOPS_attention / FLOPs:.2%}\nffn: {FLOPS_ffn / FLOPs:.2%}\nhead: {FLOPS_head / FLOPs:.2%}")

print(f"FLOPs: {FLOPs/1e9}")

# S
# attention: 33.13%
# ffn: 39.76%
# head: 27.10%

# M
# attention: 37.25%
# ffn: 50.05%
# head: 12.70%

# L
# attention: 38.25%
# ffn: 54.30%
# head: 7.45%

# XL
# attention: 37.78%
# ffn: 57.53%
# head: 4.68%

theoratical_speed = 495e12
MFU = 0.5
steps = 400000
batch_size = 1024
time = steps * batch_size * 3 * FLOPs / (MFU * theoratical_speed * 3600)
print(f"time: {time}h")