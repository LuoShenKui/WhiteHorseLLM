# 安全边界 · Security boundaries

[演示程序](../examples/agent_demo.py)只接受已审核的本地模型目录，要求有 model.safetensors，拒绝目录内的 Python 模块，关闭远程自定义代码。只生成一轮，以转义后的 JSON 打印。它没有工具执行器、网络搜索后端或密钥配置。解析失败会返回原文。数据生成器仅用 AST 解析 Python 样本的语法。

Treat model responses, tool parameters, training samples and logs as untrusted data. The preview accepts a reviewed local model directory only. It disables remote model code and prints escaped JSON for one turn. It has no execution, search or credential backend. Unsupported, malformed or multiple proposals stay plain text. Parsing or syntax checks confer no permission to run code.

```bash
python3 examples/agent_demo.py --self-test
# Optional, with a trusted local MLX export and the training environment
.venv/bin/python examples/agent_demo.py --model /path/to/local/export --query '280元打八折后再减20元是多少？'
```

不要把输出直接传入 shell、Python、浏览器或业务 API。接入真实工具需另做参数校验、最小权限隔离、网络与资源限制、敏感操作确认和审计。不要在公开问题中提供凭据、私人数据或带密钥的日志。

Never pipe output into an interpreter or API. Real integrations require separate argument validation, authorization, least privilege, isolation, network and resource limits, confirmation and auditing. Report security issues privately to the maintainer with a sanitized reproducer. Keep credentials, personal data and sensitive logs out of issues.
