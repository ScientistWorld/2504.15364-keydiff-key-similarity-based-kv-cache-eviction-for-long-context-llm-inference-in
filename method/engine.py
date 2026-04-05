"""
KEYDIFF Inference Engine: Block-wise KV Cache Management with KEYDIFF Eviction.

This module provides an inference engine that:
1. Processes input prompts in blocks (block_size=B)
2. Applies KEYDIFF eviction after each block to keep only budget tokens
3. Generates output tokens one at a time (with KEYDIFF applied after each generation step)
"""

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from typing import Optional, List, Dict, Any, Tuple
import math
from keydiff import efficient_keydiff_evict_per_head


class KEYDIFFEngine:
    """
    Inference engine that implements KEYDIFF eviction policy.

    Processes input in blocks and applies KEYDIFF eviction after each block
    to keep only `budget` tokens in the KV cache.
    """

    def __init__(
        self,
        model_name: str,
        budget: int = 8192,
        block_size: int = 128,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.float16,
        recent_window_pct: float = 0.0,
    ):
        """
        Args:
            model_name: HuggingFace model name or path
            budget: maximum KV cache size (in tokens)
            block_size: number of tokens to process per block during prefilling
            device: device to run on
            torch_dtype: data type for model weights
            recent_window_pct: percentage of budget to reserve for recent tokens (0.0 = no sliding window)
        """
        self.model_name = model_name
        self.budget = budget
        self.block_size = block_size
        self.device = device
        self.torch_dtype = torch_dtype
        self.recent_window_pct = recent_window_pct
        self.recent_window = int(budget * recent_window_pct) if recent_window_pct > 0 else 0

        print(f"Loading model {model_name}...")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            device_map=device,
            trust_remote_code=True,
        )
        self.model.eval()

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.config = self.model.config
        self.num_heads = self.config.num_attention_heads
        self.num_kv_heads = getattr(self.config, "num_key_value_heads", self.num_heads)
        self.head_dim = self.config.hidden_size // self.num_heads

        print(f"Model loaded. num_heads={self.num_heads}, num_kv_heads={self.num_kv_heads}, head_dim={self.head_dim}")

    def _apply_keydiff_eviction(
        self,
        past_key_values: Tuple[Tuple[torch.Tensor, torch.Tensor], ...],
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor], ...]:
        """
        Apply KEYDIFF eviction to the KV cache across all layers.

        Args:
            past_key_values: tuple of (k_layer, v_layer) tuples, each of shape [B, num_kv_heads, seq_len, head_dim]

        Returns:
            Evicted KV cache with at most self.budget tokens per layer
        """
        # Reshape from [B=1, num_kv_heads, seq_len, head_dim] to [num_kv_heads, seq_len, head_dim]
        evicted_kv = []
        for layer_idx, (k, v) in enumerate(past_key_values):
            # k, v: [1, num_kv_heads, seq_len, head_dim]
            k_squeezed = k.squeeze(0)  # [num_kv_heads, seq_len, head_dim]
            v_squeezed = v.squeeze(0)  # [num_kv_heads, seq_len, head_dim]

            # Check if eviction is needed
            seq_len = k_squeezed.shape[1]
            if seq_len <= self.budget:
                evicted_kv.append((k, v))
                continue

            # Apply KEYDIFF
            ev_k, ev_v = efficient_keydiff_evict_per_head(
                k_squeezed, v_squeezed, self.budget, self.recent_window
            )

            # Reshape back: [1, num_kv_heads, budget, head_dim]
            evicted_kv.append((ev_k.unsqueeze(0), ev_v.unsqueeze(0)))

        return tuple(evicted_kv)

    @torch.no_grad()
    def generate_blockwise(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> List[int]:
        """
        Generate with KEYDIFF block-wise processing.

        1. Process input in blocks of size block_size
        2. After each block, apply KEYDIFF eviction
        3. Generate tokens one at a time with KEYDIFF eviction after each

        Args:
            input_ids: [1, prompt_len] input token IDs
            max_new_tokens: maximum number of tokens to generate
            temperature: sampling temperature (0 = greedy)
            top_p: nucleus sampling parameter

        Returns:
            List of generated token IDs
        """
        self.model.eval()

        # Block-wise prefilling
        prompt_len = input_ids.shape[1]
        all_input_ids = input_ids.clone()
        past_key_values = None

        # Process prompt in blocks
        for block_start in range(0, prompt_len, self.block_size):
            block_end = min(block_start + self.block_size, prompt_len)
            block_ids = all_input_ids[:, block_start:block_end]

            outputs = self.model(
                input_ids=block_ids,
                past_key_values=past_key_values,
                use_cache=True,
            )

            past_key_values = outputs.past_key_values

            # Apply KEYDIFF after each block (except if it's the last block and within budget)
            current_seq_len = past_key_values[0][0].shape[2]
            if block_end < prompt_len or (
                block_end == prompt_len and current_seq_len > self.budget
            ):
                if current_seq_len > self.budget:
                    past_key_values = self._apply_keydiff_eviction(past_key_values)

        # Token generation
        generated_ids = []
        for _ in range(max_new_tokens):
            outputs = self.model(
                input_ids=all_input_ids[:, -1:],
                past_key_values=past_key_values,
                use_cache=True,
            )

            past_key_values = outputs.past_key_values
            logits = outputs.logits[:, -1, :]

            # Apply KEYDIFF eviction after each generated token
            if past_key_values[0][0].shape[2] > self.budget:
                past_key_values = self._apply_keydiff_eviction(past_key_values)

            # Sampling
            if temperature == 0:
                next_token = torch.argmax(logits, dim=-1)
            else:
                probs = torch.softmax(logits / temperature, dim=-1)
                if top_p < 1.0:
                    sorted_probs, sorted_indices = torch.sort(probs, descending=True)
                    cumsum = torch.cumsum(sorted_probs, dim=-1)
                    mask = cumsum > top_p
                    mask[..., 1:] = mask[..., :-1].clone()
                    mask[..., 0] = False
                    sorted_probs[mask] = 0.0
                    sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
                    next_token = torch.multinomial(sorted_probs.squeeze(0), num_samples=1)
                    next_token = sorted_indices.squeeze(0)[next_token.squeeze(0)]
                else:
                    next_token = torch.multinomial(probs.squeeze(0), num_samples=1)

            next_token = next_token.item()
            generated_ids.append(next_token)
            all_input_ids = torch.cat([all_input_ids, next_token.unsqueeze(0).unsqueeze(0)], dim=1)

            # Stop if EOS
            if next_token == self.tokenizer.eos_token_id:
                break

        return generated_ids

    @torch.no_grad()
    def generate_no_eviction(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 0.0,
    ) -> List[int]:
        """
        Generate WITHOUT eviction (full KV cache) — used as baseline.
        """
        self.model.eval()

        outputs = self.model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=(temperature > 0),
            temperature=temperature,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )

        generated = outputs[0].tolist()
        # Remove prompt tokens
        prompt_len = input_ids.shape[1]
        return generated[prompt_len:]


def create_engine(
    model_name: str,
    budget: int = 8192,
    block_size: int = 128,
    device: str = "cuda",
    recent_window_pct: float = 0.0,
) -> KEYDIFFEngine:
    """Factory function to create a KEYDIFF engine."""
    return KEYDIFFEngine(
        model_name=model_name,
        budget=budget,
        block_size=block_size,
        device=device,
        recent_window_pct=recent_window_pct,
    )
