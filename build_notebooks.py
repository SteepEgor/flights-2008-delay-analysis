"""Собирает ноутбуки из src/work_*.py (ячейки разделены маркером # %%) и исполняет их."""

from pathlib import Path

import nbformat
from nbclient import NotebookClient

BASE = Path(__file__).resolve().parent
SRC = BASE / "src"
NOTEBOOKS = BASE / "notebooks"


def split_cells(text):
    cells = []
    current = []
    for line in text.splitlines():
        if line.startswith("# %%"):
            if current:
                cells.append(current)
            current = [line]
        else:
            current.append(line)
    if current:
        cells.append(current)
    return cells


def to_notebook(path):
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}

    for chunk in split_cells(path.read_text(encoding="utf-8")):
        marker, body = chunk[0], chunk[1:]
        if "[markdown]" in marker:
            text = "\n".join(
                line[2:] if line.startswith("# ") else line[1:] if line == "#" else line
                for line in body
            ).strip()
            if text:
                nb.cells.append(nbformat.v4.new_markdown_cell(text))
        else:
            source = "\n".join(body).strip("\n")
            if source.strip():
                nb.cells.append(nbformat.v4.new_code_cell(source))
    return nb


def main():
    NOTEBOOKS.mkdir(exist_ok=True)
    for script in sorted(SRC.glob("work_0*.py")):
        nb = to_notebook(script)
        target = NOTEBOOKS / f"{script.stem}.ipynb"
        client = NotebookClient(nb, timeout=900, kernel_name="python3",
                                resources={"metadata": {"path": str(NOTEBOOKS)}})
        client.execute()
        nbformat.write(nb, target)

        errors = [
            output for cell in nb.cells if cell.cell_type == "code"
            for output in cell.get("outputs", []) if output.output_type == "error"
        ]
        images = sum(
            1 for cell in nb.cells if cell.cell_type == "code"
            for output in cell.get("outputs", [])
            if "image/png" in output.get("data", {})
        )
        print(f"{target.name}: ячеек {len(nb.cells)}, ошибок {len(errors)}, рисунков {images}")


if __name__ == "__main__":
    main()
