
import os
import argparse
from pathlib import Path
import torch
import onnx
from safetensors.torch import load_file
from src.qwen3 import Qwen3Model, QWEN_CONFIG_06_B, Qwen3Tokenizer
from src.utils import load_weights_into_qwen


onnx_model_path = "output/qwen3_0.6b.onnx"


def export_onnx(
    model: None,
    device_str: str,
    seq_length: int,
    batch_size: int,
    model_config: dict,
    use_kv_cache: bool = True,
    max_cache_length: int | None = None,
):
    """Export Qwen3 model to ONNX format with optional KV cache support.
    
    Args:
        model: The Qwen3Model instance
        device_str: Device to use (npu/cuda/cpu)
        seq_length: Sequence length for export
        batch_size: Batch size for export
        model_config: Model configuration dict
        use_kv_cache: Whether to export with KV cache support
        max_cache_length: Maximum cache length (for fixed-size cache). If None, uses dynamic size.
    """
   
    device = torch.device(device_str)
    model.eval()
    model.to(device=device, dtype=model_config["dtype"])

    if use_kv_cache:
        # Prepare input names
        input_names = ["input_ids"]
        output_names = ["logits"]
        
        # Prepare KV cache inputs (for first call, they can be None/empty)
        n_layers = model_config["n_layers"]
        num_kv_groups = model_config["n_kv_groups"]
        head_dim = model_config["head_dim"]
        dtype = model_config["dtype"]
        
        # For first call (prefill), cache is empty, so we use zeros with shape (batch, num_kv_groups, 0, head_dim)
        initial_cache_len = 0 if max_cache_length is None else max_cache_length
        
        example_inputs = [torch.randint(
            0, 
            model_config["vocab_size"], 
            (batch_size, seq_length),
            dtype=torch.long
        ).to(device)]
        
        # Add KV cache inputs - for first call, use empty tensors
        past_key_values = []
        for i in range(n_layers):
            # For ONNX export, we need actual tensors (can't use None)
            # Use empty tensors with shape (batch, num_kv_groups, 0, head_dim) for first call
            if initial_cache_len == 0:
                # Empty cache - use shape that allows concatenation
                past_k = torch.zeros(
                    (batch_size, num_kv_groups, 0, head_dim),
                    device=device,
                    dtype=dtype
                )
                past_v = torch.zeros(
                    (batch_size, num_kv_groups, 0, head_dim),
                    device=device,
                    dtype=dtype
                )
            else:
                past_k = torch.zeros(
                    (batch_size, num_kv_groups, initial_cache_len, head_dim),
                    device=device,
                    dtype=dtype
                )
                past_v = torch.zeros(
                    (batch_size, num_kv_groups, initial_cache_len, head_dim),
                    device=device,
                    dtype=dtype
                )
            past_key_values.extend([past_k, past_v])
            input_names.append(f"past_key_{i}")
            input_names.append(f"past_value_{i}")
            output_names.append(f"new_past_key_{i}")
            output_names.append(f"new_past_value_{i}")
        
        example_inputs.extend(past_key_values)
        
        # Dynamic axes
        dynamic_axes = {
            "input_ids": {0: "batch_size", 1: "seq_length"},
            "logits": {0: "batch_size", 1: "seq_length"},
        }
        
        # Add dynamic axes for KV cache (cache length dimension)
        for i in range(n_layers):
            dynamic_axes[f"past_key_{i}"] = {0: "batch_size", 2: "cache_length"}
            dynamic_axes[f"past_value_{i}"] = {0: "batch_size", 2: "cache_length"}
            dynamic_axes[f"new_past_key_{i}"] = {0: "batch_size", 2: "cache_length"}
            dynamic_axes[f"new_past_value_{i}"] = {0: "batch_size", 2: "cache_length"}
        
        print(f"Model input shape: {example_inputs[0].shape}")
        print(f"Number of layers: {n_layers}")
        print(f"KV cache shape per layer: (batch, {num_kv_groups}, cache_len, {head_dim})")
        print(f"Exporting to ONNX format with KV cache support...")
        
        # Export to ONNX using Qwen3Model.forward(input_ids, *past_key_values)
        with torch.no_grad():
            torch.onnx.export(
                model,
                tuple(example_inputs),
                f=onnx_model_path,
                input_names=input_names,
                output_names=output_names,
                dynamic_axes=dynamic_axes,
                do_constant_folding=False,
                opset_version=14,
                export_params=True,
                verbose=False,
            )
    else:
        # Original export without KV cache
        input_names = ["input_ids"]
        output_names = ["logits"]
        
        dynamic_axes = {
            "input_ids": {0: "batch_size", 1: "seq_length"},
            "logits": {0: "batch_size", 1: "seq_length"},
        }
        
        input_ids = torch.randint(
            0, 
            model_config["vocab_size"], 
            (batch_size, seq_length),
            dtype=torch.long
        ).to(device)
        
        print(f"Model input shape: {input_ids.shape}")
        print(f"Exporting to ONNX format without KV cache...")
        
        with torch.no_grad():
            torch.onnx.export(
                model,
                (input_ids,),
                f=onnx_model_path,
                input_names=input_names,
                output_names=output_names,
                dynamic_axes=dynamic_axes,
                do_constant_folding=False,
                opset_version=14,
                export_params=True,
                verbose=False
            )
    
    print(f"ONNX model exported to: {onnx_model_path}")
    
    # Verify the exported model
    try:
        onnx_model = onnx.load(onnx_model_path)
        onnx.checker.check_model(onnx_model)
        print("ONNX model verification passed!")
    except Exception as e:
        print(f"Warning: ONNX model verification failed: {e}")


if __name__ == "__main__":
    model_path = "models/Qwen3-0.6B"
    model_file = Path(model_path, "model.safetensors")

    print("Loading model...")
    model = Qwen3Model(QWEN_CONFIG_06_B)
    weights_dict = load_file(model_file)
    load_weights_into_qwen(model, QWEN_CONFIG_06_B, weights_dict)

    print("Loading tokenizer...")
    tokenizer = Qwen3Tokenizer(
        tokenizer_file_path=Path(model_path, "tokenizer.json"),
        repo_id=model_path,
        apply_chat_template=True,
        add_generation_prompt=True,
        add_thinking=True,
    )
    _ = tokenizer

    export_onnx(
        model=model,
        device_str="cuda:0",
        seq_length=2048,
        batch_size=1,
        model_config=QWEN_CONFIG_06_B,
        use_kv_cache=True,  # Enable KV cache support
    )

