import os
from pathlib import Path


def generate_directory_tree(dir_path, prefix=""):
    """
    递归生成目录的树状结构字符串。
    """
    # 🛑 过滤列表：在这里添加你不想展示的冗余文件夹或文件格式
    # 比如深度学习/3D重建项目中常见的不需要交给 AI 阅读的目录
    ignore_dirs = {
        # '.git', '.idea', '.vscode', '__pycache__', 'venv', 'env',
        # '.ipynb_checkpoints', 'node_modules', 'logs', 'checkpoints', 'datasets'
    }
    ignore_exts = {
        # '.pyc', '.pth', '.pt', '.ckpt', '.onnx', '.exe', '.zip', '.tar', '.gz'
    }

    path = Path(dir_path)
    if not path.exists() or not path.is_dir():
        return "❌ 输入的路径无效或不是一个文件夹！"

    try:
        items = list(path.iterdir())
    except PermissionError:
        return ""  # 忽略没有权限访问的文件夹

    # 过滤掉不需要的目录和文件
    valid_items = []
    for item in items:
        if item.name in ignore_dirs:
            continue
        if item.is_file() and item.suffix in ignore_exts:
            continue
        valid_items.append(item)

    # 排序：让文件夹排在前面，文件排在后面，看起来更整洁
    valid_items.sort(key=lambda x: (x.is_file(), x.name.lower()))

    tree_str = ""
    # 确定树枝符号：最后一个项目用 └──，其余用 ├──
    pointers = ["├── "] * (len(valid_items) - 1) + ["└── "] if valid_items else []

    for pointer, item in zip(pointers, valid_items):
        tree_str += f"{prefix}{pointer}{item.name}\n"
        if item.is_dir():
            # 根据当前是中间项还是最后一项，决定子目录的缩进前缀
            extension = "│   " if pointer == "├── " else "    "
            tree_str += generate_directory_tree(item, prefix=prefix + extension)

    return tree_str


if __name__ == "__main__":
    # 运行代码时输入你的目标文件夹路径
    target_directory = input("请输入你想分析的文件夹路径 (按回车默认当前目录): ").strip() or "."

    base_name = Path(target_directory).absolute().name
    print(f"\n📁 项目根目录: {base_name}")

    tree_output = generate_directory_tree(target_directory)
    print(tree_output)

    # 将结果保存到文本文档，方便你直接复制发给我
    with open("project_structure.txt", "w", encoding="utf-8") as f:
        f.write(f"📁 {base_name}\n")
        f.write(tree_output)
    print("✅ 目录树已生成，并保存至当前目录下的 'project_structure.txt' 文件中。")