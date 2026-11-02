import json, os, platform, subprocess, importlib.metadata as md
from pathlib import Path
import torch
root=Path('/root/autodl-tmp/chordscope')
packages=['torch','torchaudio','torchcodec','transformers','sglang','sgl-kernel','flashinfer-python','nvidia-cudnn-cu12']
versions={}
for package in packages:
 try: versions[package]=md.version(package)
 except md.PackageNotFoundError: versions[package]=None
report={'python':platform.python_version(),'packages':versions,'cuda_available':torch.cuda.is_available(),
        'torch_build':torch.__version__,'torch_cuda':torch.version.cuda,'cudnn':torch.backends.cudnn.version(),
        'upstream_commit':subprocess.check_output(['git','-C',str(root/'MOSS-Music'),'rev-parse','HEAD'],text=True).strip()}
if torch.cuda.is_available():
 report['gpu']={'name':torch.cuda.get_device_name(0),'total_bytes':torch.cuda.get_device_properties(0).total_memory,
                 'capability':torch.cuda.get_device_capability(0)}
 x=torch.randn(256,256,device='cuda',dtype=torch.bfloat16)
 y=x@x
 torch.cuda.synchronize()
 report['gpu_matmul_finite']=torch.isfinite(y).all().item()
(root/'reports/runtime.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
