#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
绘制任意文件夹的目录结构树
用法:
    python draw_tree.py "E:\personal\其他\瞎弄\3.中国研究生数学建模试题和历年优秀论文\2025年ABCDEF试题\E\数据集\数据集"
"""

import os
import sys
from pathlib import Path

# -------------------- 参数区 --------------------
# 1. 要扫描的根目录（命令行第1个参数，或手动改这里）
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"E:\personal\其他\瞎弄\3.中国研究生数学建模试题和历年优秀论文\2025年ABCDEF试题\E\代码\e_task1_features")

# 2. 是否同时把树写进文件
SAVE_TO_FILE = True
OUTPUT_FILE  = "tree.txt"

# 3. 是否显示文件大小（True: 1.2 MB / False: 隐藏）
SHOW_SIZE = False

# -------------------- 工具函数 ------------------
def friendly_size(byte: int) -> str:
    """ Human-readable file size """
    for unit in ("B", "KB", "MB", "GB"):
        if byte < 1024:
            return f"{byte:.1f} {unit}"
        byte /= 1024
    return f"{byte:.1f} TB"

def build_tree(p: Path, prefix: str = "", is_last: bool = True, buf=None):
    """递归地把目录树写进 buf 列表"""
    if buf is None:
        buf = []

    connector = "└── " if is_last else "├── "
    name = p.name if p.name else str(p)   # 根目录名字为空时显示全路径
    if p.is_file() and SHOW_SIZE:
        name += f"  ({friendly_size(p.stat().st_size)})"
    buf.append(prefix + connector + name)

    if p.is_dir():
        try:
            items = sorted(p.iterdir(), key=lambda x: (x.is_file(), x.name.lower()))
        except PermissionError:
            items = []
        for idx, item in enumerate(items):
            is_last_child = idx == len(items) - 1
            extension = "    " if is_last else "│   "
            build_tree(item, prefix + extension, is_last_child, buf)
    return buf

# -------------------- 主流程 --------------------
if __name__ == "__main__":
    if not ROOT.exists():
        sys.exit(f"路径不存在: {ROOT}")

    tree_lines = build_tree(ROOT)
    tree_str = "\n".join(tree_lines)

    print(tree_str)
    if SAVE_TO_FILE:
        (Path.cwd() / OUTPUT_FILE).write_text(tree_str, encoding="utf-8")
        print(f"\n已保存到: {OUTPUT_FILE}", file=sys.stderr)