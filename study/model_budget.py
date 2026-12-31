"""Count actual model parameters and conv/linear MACs for one input."""
import csv
from pathlib import Path
import sys
import torch
import torch.nn as nn
from model_factory import build_model

def main():
    torch.set_num_threads(1)
    output=csv.writer(sys.stdout)
    output.writerow(["dataset","architecture","parameters","fp32_weights_mib","fp32_params_grad_momentum_mib",
                     "conv_linear_macs_per_image","input_shape","output_shape"])
    for dataset,c,h in (("cifar10",3,32),("mnist",1,28)):
        for name in ("resnet18_v2","resnet18_v2_w025","mobilenet_v2","mobilenet_v2_w050"):
            model=build_model(name,dataset_name=dataset,device="cpu").eval()
            cost=[]
            handles=[]
            def hook(m, args, out):
                if isinstance(m,nn.Conv2d):
                    kh,kw=m.kernel_size
                    cost.append(int(out.numel())*(m.in_channels//m.groups)*kh*kw)
                elif isinstance(m,nn.Linear):
                    cost.append(int(out.numel())*m.in_features)
            for m in model.modules():
                if isinstance(m,(nn.Conv2d,nn.Linear)):
                    handles.append(m.register_forward_hook(hook))
            with torch.no_grad():
                out=model(torch.zeros(1,c,h,h))
            for h0 in handles:h0.remove()
            n=sum(p.numel() for p in model.parameters())
            output.writerow([dataset,name,n,round(n*4/2**20,4),round(n*12/2**20,4),sum(cost),
                             f"{c}x{h}x{h}",str(tuple(out.shape))])
if __name__=="__main__":
    main()
