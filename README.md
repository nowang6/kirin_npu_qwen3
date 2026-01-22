

```sh
python -u ./ddk/tools_dopt/dopt_pytorch_py3/dopt/dopt_lm/opt_main.py \
    --model-path ./models/Qwen3-0.6B \
    --dopt-config ./output_dir/dopt_config.json \
    --optimize-config ./config.yaml \
    --quant-stage stage1 \
    --block-size 128 \
    --output-dir ./output_dir/train_output
```
