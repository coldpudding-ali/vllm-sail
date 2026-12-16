# PPU Recipe CI Matrix

The [PPU Recipe CI Matrix on the Wiki](https://github.com/vllm-project/vllm-sail/wiki/PPU-Recipe-CI-Matrix)
lists configured PR `fast_sanity`, Nightly `model_sanity`, and serving presets.
See [Recipe authoring](AUTHORING.md) for the source files, gate criteria, and
verification steps.

Render the matrix for your checkout from the repository root with Python 3.10+
and PyYAML installed:

```bash
python3 scripts/ci/ppu_recipe.py render-matrix --output tests/ppu/recipe-matrix.generated.md
python3 scripts/ci/ppu_recipe.py render-matrix --check
```

Use the PR's Recipe CI Validate summary and `public-docs` artifact to review
changes.
