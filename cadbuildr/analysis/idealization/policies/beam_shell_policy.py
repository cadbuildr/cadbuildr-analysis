def select_element_family(component_kind: str) -> str:
    """``beam``, ``shell`` or ``solid`` for a kind of component."""
    if component_kind in {"plate", "sheathing", "clt_panel", "shell", "sheet_metal"}:
        return "shell"
    if component_kind in {"body", "solid"}:
        return "solid"
    return "beam"
