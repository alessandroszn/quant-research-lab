"""The installer's association of ``.qrlab`` files, checked as text (design note 14.6c).

Installing is tested by the Windows build (``.github/workflows/app-build.yml``): it installs,
reads the registry, runs the self-test, uninstalls and checks the entries are gone. Here only
the scripts are read, so nothing touches this machine's registry.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).parents[3]
INSTALLER = (ROOT / "packaging" / "installer.iss").read_text(encoding="utf-8-sig")
WORKFLOW = (ROOT / ".github" / "workflows" / "app-build.yml").read_text(encoding="utf-8")


def _section(name: str) -> list[str]:
    """Return the non-comment lines of an Inno Setup section."""
    lines = INSTALLER.splitlines()
    start = lines.index(f"[{name}]") + 1
    end = next((i for i in range(start, len(lines)) if lines[i].startswith("[")), len(lines))
    return [line for line in lines[start:end] if line.strip() and not line.startswith(";")]


def test_the_association_is_a_task_ticked_by_default() -> None:
    tasks = [line for line in _section("Tasks") if line.startswith('Name: "associate"')]
    assert tasks == [
        'Name: "associate"; Description: "{cm:AssocFileExtension,{#AppName},.qrlab}"'
    ]  # no "unchecked" flag: ticked unless the owner unticks it


def test_the_registry_entries_and_their_removal() -> None:
    assert _section("Registry") == [
        'Root: HKA; Subkey: "Software\\Classes\\.qrlab"; ValueType: string; ValueName: ""; '
        'ValueData: "QuantResearchLab.Project"; Flags: uninsdeletevalue uninsdeletekeyifempty; '
        "Tasks: associate",
        'Root: HKA; Subkey: "Software\\Classes\\.qrlab\\OpenWithProgids"; ValueType: string; '
        'ValueName: "QuantResearchLab.Project"; ValueData: ""; '
        "Flags: uninsdeletevalue uninsdeletekeyifempty; Tasks: associate",
        'Root: HKA; Subkey: "Software\\Classes\\QuantResearchLab.Project"; ValueType: string; '
        'ValueName: ""; ValueData: "Quant Research Lab project"; Flags: uninsdeletekey; '
        "Tasks: associate",
        'Root: HKA; Subkey: "Software\\Classes\\QuantResearchLab.Project\\DefaultIcon"; '
        'ValueType: string; ValueName: ""; ValueData: "{app}\\{#AppExe},0"; Tasks: associate',
        'Root: HKA; Subkey: "Software\\Classes\\QuantResearchLab.Project\\shell\\open\\command"; '
        'ValueType: string; ValueName: ""; ValueData: """{app}\\{#AppExe}"" ""%1"""; '
        "Tasks: associate",
    ]


def test_explorer_is_told_and_no_rights_are_needed() -> None:
    setup = _section("Setup")
    assert "ChangesAssociations=yes" in setup
    assert "PrivilegesRequired=lowest" in setup  # HKA is then HKCU\Software\Classes


def test_the_windows_build_checks_the_registry() -> None:
    assert '$classes = "HKCU:\\Software\\Classes"' in WORKFLOW
    assert '"$classes\\.qrlab"' in WORKFLOW
    assert '"$classes\\QuantResearchLab.Project\\shell\\open\\command"' in WORKFLOW
    assert "the .qrlab association was not removed" in WORKFLOW
