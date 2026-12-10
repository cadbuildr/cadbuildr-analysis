from cadbuildr.analysis import collect_foundation_part_instances
from cadbuildr.foundation import Assembly, Part, StringParameter


def test_collect_foundation_part_instances_returns_world_transforms() -> None:
    assy = Assembly(name=StringParameter(value="assy"))
    p1 = Part(name=StringParameter(value="p1"))
    p1.translate([1.0, 2.0, 3.0])
    assy.add_component(p1)

    p2 = Part(name=StringParameter(value="p2"))
    p2.rotate(1.57079632679, [0.0, 1.0, 0.0])
    p2.translate([4.0, 0.0, 0.0])
    assy.add_component(p2)

    instances = collect_foundation_part_instances(assy)
    names = {i.name for i in instances}

    assert "p1" in names
    assert "p2" in names
    assert len(instances) == 2

    p1_inst = next(i for i in instances if i.name == "p1")
    assert p1_inst.translation[0] == 1.0
    assert p1_inst.translation[1] == 2.0
    assert p1_inst.translation[2] == 3.0
