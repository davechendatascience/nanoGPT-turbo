
# train a miniature character-level Mamba model
out_dir = 'out-mamba-char'
eval_interval = 250 # keep frequent
eval_iters = 200
log_interval = 10
always_save_checkpoint = False

dataset = 'shakespeare_char'
gradient_accumulation_steps = 2 # simulate larger batch size
batch_size = 32
block_size = 256 # context of up to 256 previous characters

# Mamba model
n_layer = 6
n_head = 6
n_embd = 384 # 384 / 6 = 64
dropout = 0.2

use_mamba = True
d_state = 64
d_conv = 4
expand = 2

learning_rate = 1e-3
max_iters = 5000
lr_decay_iters = 5000 # make equal to max_iters usually
min_lr = 1e-4 # learning_rate / 10 usually
beta2 = 0.99 # make a bit bigger because number of tokens per iter is small

warmup_iters = 100 # not super necessary for a small model, but good practice

# on macbook also add
# device = 'cpu'  # run on cpu only
# compile = False # do not torch compile the model
