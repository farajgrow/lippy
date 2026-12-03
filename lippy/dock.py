"""Lippy's Dock icon. Lippy is a normal Dock app (Regular activation policy, LSUIElement false in
packaging/Info.plist.in): the icon is there from launch, clicking it opens Home
(home.install_reopen_handler) and its menu has Quit.

Setting `show_in_dock` False (no UI yet; settings.json) makes it a menu-bar-only app again: no
Dock icon except while a real window (Home, setup) is open, which each ask for one:

    dock.want("home", True)    # window opened
    dock.want("home", False)   # window closed
    dock.apply()               # launch / after the setting changes

Main thread.
"""
from __future__ import annotations

_owners: set[str] = set()

REGULAR, ACCESSORY = 0, 1   # NSApplicationActivationPolicyRegular / ...Accessory


def owners() -> set[str]:
    return set(_owners)


def show_in_dock() -> bool:
    try:
        from lippy import settings
        return bool(settings.get("show_in_dock", True))
    except Exception:  # noqa: BLE001
        return True


def policy() -> int:
    return REGULAR if (_owners or show_in_dock()) else ACCESSORY


def want(owner: str, on: bool) -> None:
    if on:
        _owners.add(owner)
    else:
        _owners.discard(owner)
    apply()


def apply() -> None:
    _apply(policy())


def _apply(policy: int) -> None:
    try:
        from AppKit import NSApplication
        ns = NSApplication.sharedApplication()
        if ns.activationPolicy() != policy:   # a no-op set still pokes the Dock
            ns.setActivationPolicy_(policy)
    except Exception:  # noqa: BLE001
        pass
