"""Update existing ViNorm reports without loading models or running inference."""
import json
from pathlib import Path
import re
import runpy
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def refresh(page, phase, renderer):
    old = page.read_text(encoding="utf8")
    if phase == 1:
        start = '<select id="filter">'
        if start not in old or '<tbody id="cases">' not in old:
            return False
        before, rest = old.split(start, 1)
        options, after = rest.split("</select>", 1)
        methods = re.findall(r'<option value="(E[0-3])">', options)
        if not methods:
            return False
        body, script = after.rsplit("<script>", 1)
        if "row.dataset.errors" not in script:
            return False
        new = (before + start + renderer["filter_options"](methods) + "</select>"
               + body + "<script>\n" + renderer["FILTER_SCRIPT"] + "</script></html>")
    else:
        if '<select id="mode"' not in old or '<option value="correct">' in old:
            return False
        # Reuse the original embedded JSON so other runs cannot affect this report.
        payload = old.split("const [info,rows]=", 1)[1]
        (info, rows), _ = json.JSONDecoder().raw_decode(payload)
        new = renderer["render"](info, rows)

    backup = page.with_name("report.before-filters.html")
    with backup.open("xb") as output:
        output.write(page.read_bytes())
    with tempfile.TemporaryDirectory(dir=page.parent) as tmp:
        pending = Path(tmp) / page.name
        pending.write_text(new, encoding="utf8")
        pending.replace(page)
    return True


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf8")
    count = failed = 0
    for phase, folder, script in [(1, "phase-1-normalization", "test.py"),
                                  (2, "phase-2-toxic-detection", "report.py")]:
        src = ROOT / folder / "src"
        sys.path.insert(0, str(src))
        renderer = runpy.run_path(str(src / script))
        sys.path.pop(0)
        for page in sorted((ROOT / folder / "results" / "raw").rglob("report.html")):
            try:
                if refresh(page, phase, renderer):
                    print("Đã cập nhật", page)
                    count += 1
            except (OSError, ValueError, IndexError, KeyError, TypeError) as exc:
                print("Bỏ qua", page, exc)
                failed += 1
    print(f"Đã cập nhật {count} báo cáo. Gặp lỗi ở {failed} báo cáo.")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
