import torch
from core.tools.inference_pipe import init_pipe

device = torch.device("cuda:0")
dtype = torch.bfloat16
repo_name = "amd/Nitro-P"
resolution = 1024  # or 1024

# 25-step
pipe = init_pipe(device, dtype, resolution, repo_name, "Nitro-P-1024px.safetensors")
images = pipe(prompt="a photo of a vase", width=resolution, height=resolution,
                      num_inference_steps=25, guidance_scale=4.0).images
images[0].save("output_25step.png")
exit(0)
# 1-step distilled
pipe = init_pipe(device, dtype, resolution, repo_name, "Nitro-P-512px-dist.safetensors")
images = pipe(prompt="a photo of a vase", width=resolution, height=resolution,
                      num_inference_steps=1, guidance_scale=0).images
images[0].save("output_1step.png")
