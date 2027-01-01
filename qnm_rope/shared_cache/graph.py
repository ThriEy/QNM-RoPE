"""Reusable single-token model graphs, shared by Full and QNM 2.1.

Only the model between cache calls is captured. Cache lengths, retirement,
search, response gates and packing remain live. One decoder per CUDA stream,
one active sequence, batch size one, FP32 inference.
"""

from copy import copy

import torch


def _project(block, x, pos):
    # Give the original projection a one-position RoPE view. Index selection
    # runs on device every replay. Never change the model's actual buffers.
    a = copy(block.attn)
    a._modules = a._modules.copy()
    table = a.rope
    a.rope = copy(table)
    a.rope._buffers = table._buffers.copy()
    a.rope._cos = table._cos.index_select(0, pos)
    a.rope._sin = table._sin.index_select(0, pos)
    tensors = a.compute_qkv_gamma(block.norm1(x), offset=0)
    return tuple(t[0, :, 0].contiguous() for t in tensors)


class GraphDecoder:
    @torch.no_grad()
    def __init__(self, model):
        self.model = model
        dev = model.embed.weight.device
        if model.training or dev.type != "cuda" or model.embed.weight.dtype != torch.float32:
            raise ValueError("Expected an FP32 CUDA model in eval mode")
        self.limit = min(b.attn.rope._cos.size(0) for b in model.blocks)
        self.token = torch.zeros((1, 1), dtype=torch.long, device=dev)
        self.pos = torch.zeros(1, dtype=torch.long, device=dev)
        self.outputs = [torch.zeros((b.attn.n_heads, b.attn.d_v), device=dev) for b in model.blocks]
        self.graphs = []
        self.args = []
        stream = torch.cuda.Stream(device=dev)
        stream.wait_stream(torch.cuda.current_stream(dev))

        def segment(i, residual):
            if i == 0:
                x = model.embed(self.token)
            else:
                block = model.blocks[i - 1]
                x = residual + block.attn.o_proj(self.outputs[i - 1].view(1, 1, -1))
                x = x + block.ffn(block.norm2(x))
            if i < len(model.blocks):
                return x, _project(model.blocks[i], x, self.pos)
            self.pos.add_(1)
            return model._project_logits(model.final_norm(x))[0, 0]

        # All segments run in order, so they can share one graph pool.
        pool = torch.cuda.graph_pool_handle()
        self.residuals = [None]
        for i in range(len(model.blocks) + 1):
            with torch.cuda.stream(stream):
                for _ in range(2):
                    segment(i, self.residuals[-1])
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream, pool=pool):
                result = segment(i, self.residuals[-1])
            self.graphs.append(g)
            if i < len(model.blocks):
                residual, args = result
                self.residuals.append(residual)
                self.args.append(args)
                g.replay()
                stream.wait_stream(torch.cuda.current_stream(dev))
            else:
                self.logits = result

    def reset(self, caches, clocks, offset):
        if len(caches) != len(self.args) or len(clocks) != len(caches):
            raise ValueError("Expected one cache and cumulative clock per block")
        if not 0 <= offset < self.limit:
            raise ValueError("Offset outside the captured RoPE tables")
        self.caches, self.clocks = caches, list(clocks)
        self.pos.fill_(offset)
        self.offset = offset

    @torch.no_grad()
    def step(self, token):
        if self.offset >= self.limit:
            raise ValueError("Decode exceeds the captured RoPE tables")
        self.token.copy_(token)
        for i, cache in enumerate(self.caches):
            self.graphs[i].replay()
            *qkv, rate = self.args[i]
            # New storage each step. Background readers can still use old clocks.
            self.clocks[i] = self.clocks[i] + rate
            if getattr(cache, "_pending", None) is not None and not cache.cfg.layer_scan:
                # Enqueue a stream dependency, without synchronizing the host.
                # With fast dispatch, polling can otherwise skip whole stripes.
                cache._try_commit_pending(blocking=True)
            self.outputs[i].copy_(cache.decode_step(*qkv, self.clocks[i]))
        self.graphs[-1].replay()
        self.offset += 1
        return self.logits.clone()
