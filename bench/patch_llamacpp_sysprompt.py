"""Evaluation-only patch: let llama.cpp-omni's duplex system prompt come from $OMNI_DUPLEX_SYSTEM.

Upstream hard-codes "Streaming Duplex Conversation! You are a helpful assistant." for duplex mode,
so a persona (name, business, rules) can't be set without changing code. This replaces the
literal with a helper that falls back to the original text when the env var is unset.

Usage: python3 patch_llamacpp_sysprompt.py <path/to/tools/omni/omni.cpp>
"""
import sys
from pathlib import Path

p = Path(sys.argv[1])
src = p.read_text(encoding="utf-8")
LIT = '"<|im_start|>system\\nStreaming Duplex Conversation! You are a helpful assistant.\\n<|audio_start|>"'
if "omni_duplex_sys_prefix" in src:
    print("already patched")
    sys.exit(0)
n = src.count(LIT)
assert n >= 2, f"expected >=2 occurrences, found {n}"
helper = (
    "\n// [eval patch] duplex system prompt override via $OMNI_DUPLEX_SYSTEM\n"
    "#include <cstdlib>\n"
    "static std::string omni_duplex_sys_prefix() {\n"
    "    const char * s = std::getenv(\"OMNI_DUPLEX_SYSTEM\");\n"
    "    std::string body = (s && *s) ? std::string(s) : std::string(\"Streaming Duplex Conversation! You are a helpful assistant.\");\n"
    "    return std::string(\"<|im_start|>system\\n\") + body + \"\\n<|audio_start|>\";\n"
    "}\n"
)
# insert helper after the last #include line at the top of the file
lines = src.split("\n")
last_inc = max(i for i, l in enumerate(lines[:400]) if l.startswith("#include"))
lines.insert(last_inc + 1, helper)
src = "\n".join(lines).replace(LIT, "omni_duplex_sys_prefix()")
p.write_text(src, encoding="utf-8")
print(f"patched {n} occurrences")
