def select_connector_type(component_kind: str, level: str) -> str:
    if component_kind in {"holdown", "brace", "cable"}:
        return "nonlinear_spring" if level == "detailed" else "spring"
    if component_kind in {"weld", "moment_connection"}:
        return "rigid_link"
    return "connector_element"
