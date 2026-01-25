

```sh
python -u ./ddk/tools_dopt/dopt_pytorch_py3/dopt/dopt_lm/opt_main.py \
    --model-path ./models/Qwen3-0.6B \
    --dopt-config ./output_dir/dopt_config.json \
    --optimize-config ./config.yaml \
    --quant-stage stage1 \
    --block-size 128 \
    --output-dir ./output_dir/train_outputa
```


```sh
    /home/niwang/code/kirin_npu_qwen3/ddk/tools/tools_omg/omg --model /home/niwang/code/kirin_npu_qwen3/models/Qwen3-0.6B --framework 5 \
        --output omg_out \
        --input_shape="input_embed:1,-1,1024;attention_mask:1,1,-1,2048;position_ids:1,-1;past_key_in0:2048,8,1,128;past_value_in0:2048,8,1,128;past_key_in1:2048,8,1,128;past_value_in1:2048,8,1,128;past_key_in2:2048,8,1,128;past_value_in2:2048,8,1,128;past_key_in3:2048,8,1,128;past_value_in3:2048,8,1,128;past_key_in4:2048,8,1,128;past_value_in4:2048,8,1,128;past_key_in5:2048,8,1,128;past_value_in5:2048,8,1,128;past_key_in6:2048,8,1,128;past_value_in6:2048,8,1,128;past_key_in7:2048,8,1,128;past_value_in7:2048,8,1,128;past_key_in8:2048,8,1,128;past_value_in8:2048,8,1,128;past_key_in9:2048,8,1,128;past_value_in9:2048,8,1,128;past_key_in10:2048,8,1,128;past_value_in10:2048,8,1,128;past_key_in11:2048,8,1,128;past_value_in11:2048,8,1,128;past_key_in12:2048,8,1,128;past_value_in12:2048,8,1,128;past_key_in13:2048,8,1,128;past_value_in13:2048,8,1,128;past_key_in14:2048,8,1,128;past_value_in14:2048,8,1,128;past_key_in15:2048,8,1,128;past_value_in15:2048,8,1,128;past_key_in16:2048,8,1,128;past_value_in16:2048,8,1,128;past_key_in17:2048,8,1,128;past_value_in17:2048,8,1,128;past_key_in18:2048,8,1,128;past_value_in18:2048,8,1,128;past_key_in19:2048,8,1,128;past_value_in19:2048,8,1,128;past_key_in20:2048,8,1,128;past_value_in20:2048,8,1,128;past_key_in21:2048,8,1,128;past_value_in21:2048,8,1,128;past_key_in22:2048,8,1,128;past_value_in22:2048,8,1,128;past_key_in23:2048,8,1,128;past_value_in23:2048,8,1,128;past_key_in24:2048,8,1,128;past_value_in24:2048,8,1,128;past_key_in25:2048,8,1,128;past_value_in25:2048,8,1,128;past_key_in26:2048,8,1,128;past_value_in26:2048,8,1,128;past_key_in27:2048,8,1,128;past_value_in27:2048,8,1,128;new_kv_cache_pos:-1;embed_scales:1,-1,1" \
        --dynamic_dims="1,1,1,1,1;64,64,64,64,64" \
        --input_type="past_key_in0:FP16;past_value_in0:FP16;past_key_in1:FP16;past_value_in1:FP16;past_key_in2:FP16;past_value_in2:FP16;past_key_in3:FP16;past_value_in3:FP16;past_key_in4:FP16;past_value_in4:FP16;past_key_in5:FP16;past_value_in5:FP16;past_key_in6:FP16;past_value_in6:FP16;past_key_in7:FP16;past_value_in7:FP16;past_key_in8:FP16;past_value_in8:FP16;past_key_in9:FP16;past_value_in9:FP16;past_key_in10:FP16;past_value_in10:FP16;past_key_in11:FP16;past_value_in11:FP16;past_key_in12:FP16;past_value_in12:FP16;past_key_in13:FP16;past_value_in13:FP16;past_key_in14:FP16;past_value_in14:FP16;past_key_in15:FP16;past_value_in15:FP16;past_key_in16:FP16;past_value_in16:FP16;past_key_in17:FP16;past_value_in17:FP16;past_key_in18:FP16;past_value_in18:FP16;past_key_in19:FP16;past_value_in19:FP16;past_key_in20:FP16;past_value_in20:FP16;past_key_in21:FP16;past_value_in21:FP16;past_key_in22:FP16;past_value_in22:FP16;past_key_in23:FP16;past_value_in23:FP16;past_key_in24:FP16;past_value_in24:FP16;past_key_in25:FP16;past_value_in25:FP16;past_key_in26:FP16;past_value_in26:FP16;past_key_in27:FP16;past_value_in27:FP16" \
        --output_type="lm_logits:FP32;past_key0:FP16;past_value0:FP16;past_key1:FP16;past_value1:FP16;past_key2:FP16;past_value2:FP16;past_key3:FP16;past_value3:FP16;past_key4:FP16;past_value4:FP16;past_key5:FP16;past_value5:FP16;past_key6:FP16;past_value6:FP16;past_key7:FP16;past_value7:FP16;past_key8:FP16;past_value8:FP16;past_key9:FP16;past_value9:FP16;past_key10:FP16;past_value10:FP16;past_key11:FP16;past_value11:FP16;past_key12:FP16;past_value12:FP16;past_key13:FP16;past_value13:FP16;past_key14:FP16;past_value14:FP16;past_key15:FP16;past_value15:FP16;past_key16:FP16;past_value16:FP16;past_key17:FP16;past_value17:FP16;past_key18:FP16;past_value18:FP16;past_key19:FP16;past_value19:FP16;past_key20:FP16;past_value20:FP16;past_key21:FP16;past_value21:FP16;past_key22:FP16;past_value22:FP16;past_key23:FP16;past_value23:FP16;past_key24:FP16;past_value24:FP16;past_key25:FP16;past_value25:FP16;past_key26:FP16;past_value26:FP16;past_key27:FP16;past_value27:FP16;past_key28:FP16;past_value28:FP16;past_key29:FP16;past_value29:FP16;past_key30:FP16;past_value30:FP16;past_key31:FP16;past_value31:FP16;past_key32:FP16;past_value32:FP16;past_key33:FP16;past_value33:FP16;past_key34:FP16;past_value34:FP16;past_key35:FP16;past_value35:FP16"  \
        --compress_conf ${compress_path}  \
        --save_weights_as_external_data=true \
        --platform=xxxxxx \
        --target=omc
```
