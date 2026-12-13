"""Private, isolated verification of the actual sm_103 FP32 path, including the armed skip branch."""


def main():
    import json
    import torch
    import triton
    from unittest.mock import patch
    from halo.optimizers import adamw_bf16 as adam

    assert torch.cuda.get_device_capability() == (10, 3)
    assert adam._tensors_per_launch(torch.device('cuda', 0)) == 256
    torch.manual_seed(458)
    gen = torch.Generator(device='cuda').manual_seed(824)
    dims = [1, 17, 257, 8192, 65541, 1048576] + [32] * 259

    def flat(n, offset=False):
        return torch.randn(n + int(offset), device='cuda', generator=gen)[int(offset):]

    left = [torch.nn.Parameter(flat(n, i == 2)) for i, n in enumerate(dims)]
    right = [torch.nn.Parameter(p.detach().clone()) for p in left]
    assert left[2].data_ptr() % 16 == 4

    def optimizer(params, fused):
        split = 4
        groups = [dict(params=params[:split], param_names=[f'p{i}' for i in range(split)],
                       weight_decay=0.1, betas=(0.9, 0.95)),
                  dict(params=params[split:], param_names=[f'p{i}' for i in range(split, len(params))])]
        return adam.AdamWBF16(groups, lr=5e-6, weight_decay=0., use_triton=fused)

    f, e = optimizer(left, True), optimizer(right, False)
    sizes = []
    send = adam._fused_adam_step

    def counted(updates, scale, skip):
        assert skip is not None
        sizes.append(len(updates))
        send(updates, scale, skip)

    def bits(tensor):
        return tensor.detach().view(torch.int32)

    with patch.object(adam, '_fused_adam_step', counted):
        for step in range(1, 9):
            skipped = step == 4
            for i, (p, q) in enumerate(zip(left, right, strict=True)):
                grad = flat(p.numel(), i == 2)
                if i == 5:
                    grad[:1024].mul_(1e-20)
                if skipped:
                    grad.fill_(float('inf'))
                p.grad = grad
                q.grad = grad.clone()
            if skipped:
                before = [(bits(p).clone(), bits(f.state[p]['exp_avg']).clone(), bits(f.state[p]['exp_avg_sq']).clone())
                          for p in left]
            start = len(sizes)
            for opt in (f, e):
                opt.skip_next_step_if(torch.tensor(skipped, device='cuda'))
                if step % 2:
                    opt.defer_grad_scale(torch.tensor(0.003175, device='cuda'))
                opt.step()
                opt.settle_step(skipped)
            assert sum(sizes[start:]) == len(left) and 256 in sizes[start:]
            for i, (p, q) in enumerate(zip(left, right, strict=True)):
                assert f.state[p]['step'] == e.state[q]['step'] == step - int(step >= 4)
                for j, name in enumerate(('weight', 'exp_avg', 'exp_avg_sq')):
                    x, y = (p, q) if j == 0 else (f.state[p][name], e.state[q][name])
                    assert torch.equal(bits(x), bits(y)), (step, i, name)
                    if skipped:
                        assert torch.equal(bits(x), before[i][j]), ('rollback', i, name)
            if step == 2:
                small = f.state[left[5]]['exp_avg_sq'][:1024]
                subnormal = ((small > 0) & (small < torch.finfo(small.dtype).tiny)).sum().item()
                assert subnormal > 0
    # Negative control for the division check. Build the eager step-1 state and change only the denominator
    # from multiplication by a scalar's reciprocal to a true tensor division. lr=1 makes the difference visible.
    p = torch.nn.Parameter(flat(65541))
    p.grad = flat(p.numel())
    start = p.detach().clone()
    opt = adam.AdamWBF16([('division', p)], lr=1.0, weight_decay=0., use_triton=False)
    opt.step()
    _, _, size, bc, eps, _ = adam._step_hparams(opt.param_groups[0], 1)
    m, v = (opt.state[p][s] for s in ('exp_avg', 'exp_avg_sq'))
    altered = start.addcdiv(m, (v.sqrt() / torch.full_like(v, bc)).add_(eps), value=-size)
    changed = torch.count_nonzero(bits(altered) != bits(p)).item()
    assert changed > 0
    print(json.dumps(dict(torch=torch.__version__, triton=triton.__version__, shapes=len(dims), elements=sum(dims),
                          steps=8, skipped=4, subnormal_moments=subnormal, negative_control_differences=changed,
                          tensors_in_launch=sizes, weights_and_moments_equal_bits=True)), flush=True)


if __name__ == '__main__':
    main()
