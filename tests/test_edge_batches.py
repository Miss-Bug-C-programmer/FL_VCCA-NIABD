"""Role-batch checks without external datasets or GPU."""
import math
import pytest
import torch
import data_utils as du
from trainer import ProxyKDBatches
from model_factory import build_model

@pytest.mark.parametrize("dataset_name,channels,size",[("cifar10",3,32),("mnist",1,28)])
def test_role_loaders_same_sample_order_and_private_partition(monkeypatch,dataset_name,channels,size):
    n=720
    # A unique row identifier in the first pixel helps check the exact order.
    samples=torch.arange(n,dtype=torch.float32).reshape(n,1,1,1).expand(n,channels,size,size)
    labels=torch.arange(n)%10
    ds=du.TensorImageDataset(samples,labels)
    monkeypatch.setattr(du,"_load_dataset_pair",lambda *args:(ds,ds))
    common=dict(dataset_path=".",dataset_name=dataset_name,num_clients=4,
                seed=2,batch_size=64,client_batch_size=32,server_batch_size=64,
                server_eval_batch_size=128,partition_scheme="dirichlet",
                label_skew_classes=2,quantity_skew_alpha=.5,
                dirichlet_alpha=.5,proxy_ratio=.1,proxy_dataset_size=500)
    sync=du.get_dataloaders(**common)
    plan=du.build_federated_data_plan(**common)
    server=du.build_server_dataloaders_from_plan(plan)
    assert plan.batch_size==32
    assert len(plan.proxy_indices)==500
    assert sync["proxy"].batch_size==server["proxy"].batch_size==64
    assert sync["val"].batch_size==sync["test"].batch_size==server["val"].batch_size==server["test"].batch_size==128
    assert len(sync["proxy"])==len(server["proxy"])==8
    assert len(sync["client_proxy"])==16
    labels=torch.cat([y for _,y in sync["proxy"]])
    assert len(labels)==500
    expected=torch.tensor(plan.proxy_indices,dtype=torch.float32)
    assert torch.equal(torch.cat([x[:,0,0,0] for x,_ in server["proxy"]]),expected)
    assert torch.equal(torch.cat([x[:,0,0,0] for x in sync["client_proxy"]]),expected)
    frozen=expected[:,None].repeat(1,10)
    for cid in range(4):
        client,proxy=du.build_client_dataloaders_from_plan(plan,client_id=cid)
        assert client.batch_size==sync["client"][cid].batch_size==proxy.batch_size==32
        assert tuple(client.dataset.indices)==tuple(sync["client"][cid].dataset.indices)
        assert isinstance(next(iter(proxy)),torch.Tensor)
        assert torch.equal(torch.cat([x[:,0,0,0] for x in proxy]),expected)
        kd=ProxyKDBatches(proxy,frozen)
        assert kd.batches_per_pass==16
        for _ in range(16):
            x,target=kd.next()
            assert torch.equal(x[:,0,0,0],target[:,0])
        assert kd.cursor==500
    assert all(isinstance(x,torch.Tensor) for x in sync["client_proxy"])

def test_legacy_shared_batch_and_invalid_values():
    assert du.resolve_role_batches(64)==(64,64,64)
    assert du.resolve_role_batches(64,32,128)==(32,128,128)
    for invalid in (0,-1,1.5,True):
        with pytest.raises(ValueError):
            du.resolve_role_batches(64,invalid)

@pytest.mark.parametrize("dataset_name,channels,size",[("cifar10",3,32),("mnist",1,28)])
@pytest.mark.parametrize("name",["resnet18_v2_w025","mobilenet_v2_w050"])
def test_lite_models_keep_singleton_tail(name,dataset_name,channels,size):
    model=build_model(name,dataset_name=dataset_name,device="cpu")
    model.train()
    assert 680_000<sum(p.numel() for p in model.parameters())<720_000
    with torch.no_grad():
        assert tuple(model(torch.zeros(1,channels,size,size)).shape)==(1,10)
