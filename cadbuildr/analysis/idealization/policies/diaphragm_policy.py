def select_diaphragm_representation(level: str) -> str:
    if level == "simplified":
        return "rigid_diaphragm"
    if level == "detailed":
        return "orthotropic_shell"
    return "semi_rigid_macro"
