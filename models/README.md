# 模型权重目录

请将 SAM3 图像模型权重放在此目录，并保持文件名为：

```text
models/sam3.pt
```

`sam3.pt` 约 3.45 GB，超过 GitHub 单文件大小限制，因此已被 `.gitignore` 排除，不会随代码仓库上传。

请先在 [Meta SAM3 Hugging Face 页面](https://huggingface.co/facebook/sam3)申请模型访问权限，然后登录并下载：

```bash
hf auth login
hf download facebook/sam3 sam3.pt --local-dir models
```

模型的使用须遵守 Meta SAM3 对应的许可条款。
