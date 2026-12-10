"""Analysis reads material properties from the Foundation materials library."""

import pytest

from cadbuildr.analysis import MaterialModel, component_materials
from cadbuildr.foundation import Assembly, Material, Part, StringParameter
from cadbuildr.foundation.materials import MATERIAL_LIBRARY, UnknownMaterial


def _part(name: str, material: str | None = None) -> Part:
    part = Part(name=StringParameter(value=name))
    if material:
        part.set_material(Material(name=material))
    return part


def test_beam_material_is_the_library_record():
    record = MATERIAL_LIBRARY["s235"]
    model = MaterialModel.from_library("S235")
    assert model.name == "S235"
    assert model.density == record.density
    assert model.young_modulus == record.young_modulus
    assert model.poisson_ratio == record.poisson_ratio


def test_beam_material_without_stiffness_is_an_error():
    with pytest.raises(UnknownMaterial, match="young_modulus"):
        MaterialModel.from_library("water")
    with pytest.raises(UnknownMaterial, match="unobtainium"):
        MaterialModel.from_library("unobtainium")


def test_component_materials_by_path():
    frame = Assembly(name=StringParameter(value="frame"))
    frame.add_component(_part("rail", "Aluminium 6061-T6"))
    frame.add_component(_part("bracket", "S235"))

    materials = component_materials(frame)

    assert materials == {
        "rail": MATERIAL_LIBRARY["6061_t6"],
        "bracket": MATERIAL_LIBRARY["s235"],
    }
    assert component_materials(_part("lone", "PLA")) == {
        "lone": MATERIAL_LIBRARY["pla"]
    }


def test_missing_or_unknown_material_stops_before_a_solve():
    frame = Assembly(name=StringParameter(value="frame"))
    frame.add_component(_part("rail", "S235"))
    frame.add_component(_part("cover"))
    frame.add_component(_part("gasket", "unobtainium"))

    with pytest.raises(UnknownMaterial) as error:
        component_materials(frame)

    message = str(error.value)
    assert "cover: no material" in message
    assert "gasket: unknown material 'unobtainium'" in message
    assert "rail" not in message
