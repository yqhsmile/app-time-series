"""
pip install transformers==4.40.1 # Use this version and Python 3.10 for stable compatibility
"""
import torch
from transformers import AutoModelForCausalLM

# load pretrain model
# supports different lookback/forecast lengths
#model = AutoModelForCausalLM.from_pretrained('thuml/sundial-base-128m', trust_remote_code=True) 
local_model_path = '/home/yangquanhui/work/app-time-series/models/sundial-base-128m'
model = AutoModelForCausalLM.from_pretrained(local_model_path, trust_remote_code=True)

# prepare input
batch_size, lookback_length = 1, 2880 
seqs = torch.randn(batch_size, lookback_length)

# Note that Sundial can generate multiple probable predictions
forecast_length = 96 
num_samples = 20

output = model.generate(seqs, max_new_tokens=forecast_length, num_samples=num_samples)

# use raw predictions for mean/quantiles/confidence-interval estimation
print(output.shape) 
