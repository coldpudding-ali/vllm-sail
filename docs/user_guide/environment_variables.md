# Runtime Environment Variables

The [runtime variable reference on the Wiki](https://github.com/vllm-project/vllm-sail/wiki/Runtime-Environment-Variables)
lists the declared defaults, choices, and compatibility aliases from
[`vllm_sail/envs.py`](../../vllm_sail/envs.py). See [Configuration](configuration.md)
for usage, precedence rules, and model-specific behavior, and
[HGGC kernels](../developer_guide/kernels.md#build-settings) for build settings.

Render the reference for your checkout from the repository root:

```bash
python tools/render_env_docs.py
python tools/render_env_docs.py --check
```

Open `docs/user_guide/environment_variables.generated.md`, or pass
`--output -` for stdout.
