Update `datasets` in `test.py` and set `--patch_size` to match the native image resolution:

```bash
# 128 × 128 whole-image evaluation (default)
python test.py --rate 1 --alpha 9 --patch_size 128 --device 0

# 256 × 256 cross-resolution whole-image evaluation
python test.py --rate 1 --alpha 9 --patch_size 256 --device 0

# 512 × 512 cross-resolution whole-image evaluation
python test.py --rate 1 --alpha 9 --patch_size 512 --device 0
```