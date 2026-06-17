from modelscope import snapshot_download

model_dir = snapshot_download('qwen/Qwen3-VL-8B-Instruct', cache_dir='/root/autodl-tmp/model_cache')
print(f"模型已下载到: {model_dir}")