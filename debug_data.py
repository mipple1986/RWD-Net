"""
诊断脚本：打印 STARE 和 CHASE_DB1 的实际目录结构。
直接在 PyCharm 里 Run 即可，不需要 shell。
"""
import os
from pathlib import Path


def print_tree(root, prefix="", max_depth=3, current_depth=0):
    """递归打印目录树"""
    if current_depth >= max_depth:
        return
    root = Path(root)
    if not root.exists():
        print(f"{prefix}[不存在] {root}")
        return
    try:
        items = sorted(root.iterdir())
    except (PermissionError, OSError) as e:
        print(f"{prefix}[无法访问] {root}: {e}")
        return

    for item in items:
        if item.is_dir():
            try:
                n = len(list(item.iterdir()))
            except (PermissionError, OSError):
                n = "?"
            print(f"{prefix}[DIR]  {item.name}/  ({n} 项)")
            print_tree(item, prefix + "      ",
                       max_depth, current_depth + 1)
        else:
            size = item.stat().st_size
            print(f"{prefix}[FILE] {item.name}  ({size} bytes)")


def main():
    project_root = Path(__file__).resolve().parent

    for ds_name in ["STARE", "CHASE_DB1"]:
        root = project_root / "data" / "raw" / ds_name
        print(f"\n{'='*70}")
        print(f"数据集: {ds_name}")
        print(f"路径: {root}")
        print(f"存在: {'✓' if root.exists() else '✗'}")
        print(f"{'='*70}")
        if root.exists():
            print_tree(root, max_depth=3)
        else:
            print(f"目录不存在！")


if __name__ == "__main__":
    main()