import ast
import math
import unittest
from pathlib import Path

import torch


class TestDsv4Sm120PrefillAndDirectSwa(unittest.TestCase):
    def test_direct_swa_page_size(self):
        # Verify SWA write paths use get_swa_key_page_size() instead of hardcoding self.swa_page_size.
        base_dir = Path(__file__).resolve().parents[4]
        mem_pool_path = (
            base_dir / "python" / "sglang" / "srt" / "mem_cache" / "deepseek_v4_memory_pool.py"
        )
        code = mem_pool_path.read_text(encoding="utf-8")
        self.assertIn("page_size=self.get_swa_key_page_size()", code)
        self.assertNotIn('page_size=self.swa_page_size,\n            type="flashmla"', code)

        model_path = base_dir / "python" / "sglang" / "srt" / "models" / "deepseek_v4.py"
        model_code = model_path.read_text(encoding="utf-8")
        self.assertIn("swa_page_size = token_to_kv_pool.get_swa_key_page_size()", model_code)
        self.assertIn("token_to_kv_pool.get_swa_key_page_size(),\n                    False", model_code)

    def test_triton_kernel_ast_signature_and_sink_guard(self):
        base_dir = Path(__file__).resolve().parents[4]
        kernel_path = (
            base_dir / "python" / "sglang" / "kernels" / "ops" / "attention" / "dsv4" / "triton_sparse_mla_prefill.py"
        )
        source = kernel_path.read_text(encoding="utf-8")
        tree = ast.parse(source)

        funcs = {
            node.name: node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef)
        }
        self.assertIn("_sparse_mla_prefill_dsv4_kernel", funcs)
        kernel_args = [a.arg for a in funcs["_sparse_mla_prefill_dsv4_kernel"].args.args]
        self.assertIn("HAS_SINK", kernel_args)
        self.assertIn("IDX64", kernel_args)
        self.assertIn("sink_ptr = attn_sink if attn_sink is not None else q", source)

    def test_sm120_sparse_prefill_online_softmax_math(self):
        # Mirror the kernel's online softmax initialization (m_0 = sink, l_0 = 1.0 when HAS_SINK)
        # across tile splits and verify against exact FP64 reference over cat([scores, sink]).
        torch.manual_seed(0)
        b, h, d_qk, d_v = 3, 4, 512, 512
        seq_len = 12
        q = torch.randn(b, h, d_qk, dtype=torch.bfloat16)
        kv = torch.randn(seq_len, d_qk, dtype=torch.bfloat16)
        indices = torch.tensor(
            [
                [0, 1, 2, -1, 5, 7, 9, -1],
                [1, 2, -1, -1, -1, -1, -1, -1],
                [0, 2, 4, 6, 8, 10, 11, 3],
            ],
            dtype=torch.int32,
        )
        topk_length = torch.tensor([6, 0, 8], dtype=torch.int32)
        # Include huge positive sink (> qk) and large negative sink (< qk).
        attn_sink = torch.tensor([100.0, -100.0, 20.0, 0.0], dtype=torch.float32)
        sm_scale = 1.0 / math.sqrt(d_qk)

        for has_sink in (True, False):
            block_n = 3
            out_online = torch.zeros(b, h, d_v, dtype=torch.float64)
            out_ref = torch.zeros(b, h, d_v, dtype=torch.float64)

            for t in range(b):
                k_len = int(topk_length[t].item())
                valid_rows = [
                    int(indices[t, idx].item())
                    for idx in range(k_len)
                    if int(indices[t, idx].item()) >= 0
                ]
                for head in range(h):
                    q_th = q[t, head].to(torch.float64)
                    # Kernel-mirror online softmax by tiles of block_n.
                    if has_sink:
                        m_i = float(attn_sink[head].item())
                        l_i = 1.0
                    else:
                        m_i = float("-inf")
                        l_i = 0.0
                    acc = torch.zeros(d_v, dtype=torch.float64)

                    for k0 in range(0, k_len, block_n):
                        chunk = indices[t, k0 : min(k0 + block_n, k_len)]
                        valid_mask = chunk >= 0
                        if not torch.any(valid_mask):
                            continue
                        tile_rows = chunk[valid_mask].long()
                        kv_tile = kv[tile_rows].to(torch.float64)
                        qk = (kv_tile @ q_th) * sm_scale
                        m_new = max(m_i, float(qk.max().item()))
                        m_safe = 0.0 if m_new == float("-inf") else m_new
                        alpha = 0.0 if m_i == float("-inf") else math.exp(m_i - m_safe)
                        p = torch.exp(qk - m_safe)
                        l_i = l_i * alpha + float(p.sum().item())
                        acc = acc * alpha + (p @ kv_tile)
                        m_i = m_new

                    l_safe = 1.0 if l_i == 0.0 else l_i
                    out_online[t, head] = acc / l_safe

                    # Exact FP64 reference over cat([scores, sink]).
                    if not valid_rows:
                        out_ref[t, head] = 0.0
                    else:
                        kv_all = kv[valid_rows].to(torch.float64)
                        scores = (kv_all @ q_th) * sm_scale
                        if has_sink:
                            all_logits = torch.cat(
                                [scores, torch.tensor([float(attn_sink[head].item())], dtype=torch.float64)]
                            )
                            probs = torch.softmax(all_logits, dim=0)[:-1]
                        else:
                            probs = torch.softmax(scores, dim=0)
                        out_ref[t, head] = probs @ kv_all

                # k_len == 0 row must remain exact zeros even when has_sink=True.
                if t == 1:
                    self.assertTrue(torch.all(out_online[t] == 0.0))

            self.assertTrue(
                torch.allclose(out_online, out_ref, atol=1e-12, rtol=1e-12),
                f"mismatch with has_sink={has_sink}: max_err={(out_online - out_ref).abs().max()}",
            )


if __name__ == "__main__":
    unittest.main()