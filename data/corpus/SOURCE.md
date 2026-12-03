# Prompt corpus

`tinyshakespeare.txt` is the "Tiny Shakespeare" file from
<https://github.com/karpathy/char-rnn> (`data/tinyshakespeare/input.txt`, commit
`370cbcd448eb7daf32f21a6be560b70e0b33c4e3`): about 1.1 MB of concatenated plays by William
Shakespeare, whose text is in the public domain.

SHA-256: `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`

The benchmark prompts are slices of this file (see `gpubench/prompts.py`), so every model and every
GPU receives byte-identical prompts.
