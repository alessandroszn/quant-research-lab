r"""``packaging/checksums.py``: the release's ``SHA256SUMS.txt`` (design note 18.2).

The expected hashes are the published SHA-256 reference values of ``hello\n`` and of the empty
input, written here before the code; the workflows add independent checks (``Get-FileHash``
on Windows, GNU ``sha256sum -c`` on Linux).
"""

from __future__ import annotations

from pathlib import Path

import checksums
import pytest

ROOT = Path(__file__).parents[3]
HELLO = "5891b5b522d5df086d0ff0b110fbd9d21bb4fc7163af34d08286a2e846f6be03"  # b"hello\n"
EMPTY = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"  # b""


def _two_files(folder: Path) -> tuple[Path, Path]:
    wheel = folder / "q-1.0-py3-none-any.whl"
    wheel.write_bytes(b"hello\n")
    setup = folder / "Q-1.0-win64-setup.exe"
    setup.write_bytes(b"")
    return wheel, setup


# ---------------------------------------------------------------------------- write
def test_write_gives_sorted_lf_lines_in_the_sha256sum_format(tmp_path: Path) -> None:
    wheel, setup = _two_files(tmp_path)
    out = tmp_path / "SHA256SUMS.txt"
    checksums.write([wheel, setup], out)
    assert out.read_bytes() == (
        f"{EMPTY}  Q-1.0-win64-setup.exe\n{HELLO}  q-1.0-py3-none-any.whl\n"
    ).encode("ascii")  # sorted by name (uppercase first), two spaces, LF, a final newline


def test_write_names_only_the_base_name(tmp_path: Path) -> None:
    sub = tmp_path / "dist"
    sub.mkdir()
    wheel, _ = _two_files(sub)
    out = tmp_path / "SHA256SUMS.txt"
    checksums.write([wheel], out)
    assert out.read_text(encoding="ascii") == f"{HELLO}  q-1.0-py3-none-any.whl\n"


def test_write_refuses(tmp_path: Path) -> None:
    out = tmp_path / "SHA256SUMS.txt"
    (tmp_path / "sub").mkdir()
    for name in ("a.whl", "sub/a.whl"):
        (tmp_path / name).write_bytes(b"x")
    cases = [
        ([], "no files"),
        ([tmp_path / "a.whl", tmp_path / "sub" / "a.whl"], "two files named 'a.whl'"),
        ([tmp_path / "*a.whl"], "cannot be listed"),  # refused by name, before any read
        ([tmp_path / "missing.whl"], "not a file"),
        ([tmp_path / "a.whl", out], "lists itself"),
    ]
    for files, message in cases:
        with pytest.raises(ValueError, match=message):
            checksums.write(files, out)
        assert not out.exists()  # nothing written on a refusal


def test_a_name_is_refused_before_any_file_is_read() -> None:
    for name in ("a\nb", "a\rb", "a\\b", "*a", ""):
        with pytest.raises(ValueError, match="cannot be listed"):
            checksums.check_name(name)
    checksums.check_name("QuantResearchLab-1.4.0-win64.zip")  # an ordinary name passes


# ---------------------------------------------------------------------------- check
def test_check_passes_on_what_write_wrote(tmp_path: Path) -> None:
    wheel, setup = _two_files(tmp_path)
    out = tmp_path / "SHA256SUMS.txt"
    checksums.write([wheel, setup], out)
    assert checksums.check(out) == []


def test_check_accepts_crlf_uppercase_and_binary_mode(tmp_path: Path) -> None:
    _two_files(tmp_path)
    sums = tmp_path / "SHA256SUMS.txt"
    sums.write_bytes(
        f"{EMPTY.upper()}  Q-1.0-win64-setup.exe\r\n{HELLO} *q-1.0-py3-none-any.whl\r\n".encode()
    )  # what Get-FileHash plus Set-Content wrote before 18.2, and sha256sum's binary mode
    assert checksums.check(sums) == []


def test_check_names_a_changed_and_a_missing_file(tmp_path: Path) -> None:
    wheel, setup = _two_files(tmp_path)
    sums = tmp_path / "SHA256SUMS.txt"
    checksums.write([wheel, setup], sums)
    wheel.write_bytes(b"hello!\n")
    setup.unlink()
    assert checksums.check(sums) == [
        "Q-1.0-win64-setup.exe: missing",
        "q-1.0-py3-none-any.whl: hash differs",
    ]


@pytest.mark.parametrize(
    "text",
    [
        "",
        "\n",
        f"{HELLO} q.whl\n",  # one space: no mode character
        f"{HELLO[:-1]}  q.whl\n",  # 63 hex digits
        f"{HELLO[:-1]}g  q.whl\n",  # not hex
        f"{HELLO}  \n",  # no name
        f"{HELLO}  ../q.whl\n",  # a path, not a name next to the sums file
        f"{HELLO}  q.whl\n{HELLO}  q.whl\n",  # the same name twice
    ],
)
def test_check_refuses_a_malformed_file(tmp_path: Path, text: str) -> None:
    (tmp_path / "q.whl").write_bytes(b"hello\n")
    sums = tmp_path / "SHA256SUMS.txt"
    sums.write_bytes(text.encode())
    with pytest.raises(ValueError, match=r"SHA256SUMS\.txt"):
        checksums.check(sums)


def test_large_files_are_hashed_in_blocks(tmp_path: Path) -> None:
    big = tmp_path / "big.zip"
    big.write_bytes(b"hello\n" * 400_000)  # 2.4 MB, more than one block
    # the hash from GNU sha256sum on `yes hello | head -n 400000`, not from Python
    sums = tmp_path / "SHA256SUMS.txt"
    checksums.write([big], sums)
    assert sums.read_text(encoding="ascii") == (
        "0a1d2e87635d06943de9aca54c61ca865d531478c8629c92fa5f56ccceef2a28  big.zip\n"
    )


# ---------------------------------------------------------------------------- the command
def test_the_command_writes_and_checks(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    wheel, setup = _two_files(tmp_path)
    sums = tmp_path / "SHA256SUMS.txt"
    assert checksums.main(["write", str(sums), str(wheel), str(setup)]) == 0
    assert checksums.main(["check", str(sums)]) == 0
    assert capsys.readouterr().out == (
        f"wrote {sums} (2 files)\nQ-1.0-win64-setup.exe: OK\nq-1.0-py3-none-any.whl: OK\n"
    )
    wheel.write_bytes(b"changed")
    assert checksums.main(["check", str(sums)]) == 1
    captured = capsys.readouterr()
    assert captured.out == "Q-1.0-win64-setup.exe: OK\n"
    assert captured.err == "checksums: q-1.0-py3-none-any.whl: hash differs\n"


def test_the_command_reports_a_refusal_and_bad_usage(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sums = tmp_path / "SHA256SUMS.txt"
    assert checksums.main(["write", str(sums)]) == 1
    assert capsys.readouterr().err == "checksums: no files to list\n"
    sums.write_bytes(b"")
    assert checksums.main(["check", str(sums)]) == 1
    assert "no lines" in capsys.readouterr().err
    for argv in ([], ["write"], ["check"], ["check", "a", "b"], ["hash", "a"]):
        assert checksums.main(argv) == 2
        assert capsys.readouterr().err.startswith("usage: checksums.py")


# ---------------------------------------------------------------------------- the workflows
def test_the_windows_build_writes_with_the_script_and_checks_with_get_filehash() -> None:
    workflow = (ROOT / ".github" / "workflows" / "app-build.yml").read_text(encoding="utf-8")
    step = workflow[workflow.index("- name: Checksums and sizes") :]
    step = step[: step.index("- uses: actions/upload-artifact")]
    assert "packaging/checksums.py write dist/SHA256SUMS.txt" in step
    assert "Get-FileHash" in step
    assert "Set-Content" not in step  # the old writer, with Windows line endings


def test_the_release_lists_every_file_and_checks_with_sha256sum() -> None:
    workflow = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    job = workflow[workflow.index("  github-release:") :]
    job = job[: job.index("\n  testpypi:")]
    write = job.index("python3 packaging/checksums.py write release/SHA256SUMS.txt")
    verify = job.index("sha256sum -c SHA256SUMS.txt")
    create = job.index("gh release create")
    assert write < verify < create  # the draft is created only after both
    assert "actions/checkout" in job  # for the script
